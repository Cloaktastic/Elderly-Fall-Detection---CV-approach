import torch
import torch.nn as nn
import torch.nn.functional as F

# ==== small utils ====
def channel_shuffle(x, groups: int = 2):
    b, c, h, w = x.size()
    assert c % groups == 0
    x = x.view(b, groups, c // groups, h, w)
    x = x.permute(0, 2, 1, 3, 4).contiguous()
    return x.view(b, c, h, w)

class DepthwiseConv(nn.Module):
    def __init__(self, c, k=3, s=1, p=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c, c, k, s, p, groups=c, bias=False)
        self.bn   = nn.BatchNorm2d(c)
        self.act  = nn.SiLU(inplace=True) if act else nn.Identity()
    def forward(self, x):
        x = self.conv(x); x = self.bn(x); x = self.act(x)
        return x

# ==== GSConv ====
# 1x1 -> depthwise -> concat -> shuffle -> 1x1
class GSConv(nn.Module):
    def __init__(self, c_in, c_out, expand=1.0):
        super().__init__()
        mid = max(8, int(c_out * expand))
        self.pw = nn.Sequential(
            nn.Conv2d(c_in, mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.dw = DepthwiseConv(mid, k=3, s=1, p=1, act=True)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 2, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )
    def forward(self, x):
        m1 = self.pw(x)
        m2 = self.dw(m1)
        x  = torch.cat([m1, m2], dim=1)
        x  = channel_shuffle(x, groups=2)
        return self.fuse(x)

# ==== Weighted fusion ====
class WeightedFuse(nn.Module):
    def __init__(self, n_inputs: int, eps: float = 1e-4):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))
        self.eps = eps
    def forward(self, xs):
        ws = F.relu(self.w)
        ws = ws / (ws.sum() + self.eps)
        out = 0
        for wi, xi in zip(ws, xs):
            out = out + wi * xi
        return out

# ==== Up/Down helpers ====
class Up(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.reduce = GSConv(c_in, c_out)
    def forward(self, x, size=None, scale_factor=2):
        x = self.reduce(x)
        if size is not None:
            x = F.interpolate(x, size=size, mode="nearest")
        else:
            x = F.interpolate(x, scale_factor=scale_factor, mode="nearest")
        return x

class Down(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.down = nn.Sequential(
            DepthwiseConv(c_in, k=3, s=2, p=1, act=True),
            GSConv(c_in, c_out),
        )
    def forward(self, x):
        return self.down(x)

# ==== WFPN (A1/A2 + weighted fusion + GSConv) ====
class WFPN(nn.Module):
    """
    Inputs : [P3, P4, P5] with channels like [256, 512, 1024]
    Outputs: [O3, O4, O5] same spatial strides as inputs
    """
    def __init__(self, channels=(256, 512, 1024)):
        super().__init__()
        if isinstance(channels, (list, tuple)):
            c3, c4, c5 = channels
        else:
            raise ValueError("channels must be a list/tuple like [256,512,1024]")

        # lateral
        self.lat3 = GSConv(c3, c3)
        self.lat4 = GSConv(c4, c4)
        self.lat5 = GSConv(c5, c5)

        # top-down P5->P4
        self.up5to4 = Up(c5, c4)
        self.fuse54 = WeightedFuse(2)
        self.refine4 = GSConv(c4, c4)

        # A1: deep->shallow non-adjacent P5->P3
        self.up5to3 = GSConv(c5, c3)
        self.up4to3 = Up(c4, c3)             # regular top-down P4->P3
        self.fuse43 = WeightedFuse(3)
        self.refine3 = GSConv(c3, c3)

        # bottom-up N3->N4
        self.down3to4 = Down(c3, c4)
        self.fuse34 = WeightedFuse(2)
        self.rebottom4 = GSConv(c4, c4)

        # A2: shallow->deep P3->P5 (+ N4->P5)
        self.down3to5 = Down(c3, c5)
        self.down4to5 = Down(c4, c5)
        self.fuse45 = WeightedFuse(3)
        self.rebottom5 = GSConv(c5, c5)

        # outputs
        self.out3 = GSConv(c3, c3)
        self.out4 = GSConv(c4, c4)
        self.out5 = GSConv(c5, c5)

    def forward(self, xs):
        p3, p4, p5 = xs  # [B,C,H,W]

        # lateral
        p3 = self.lat3(p3); p4 = self.lat4(p4); p5 = self.lat5(p5)

        # top-down
        p5_up_to_p4 = self.up5to4(p5, size=p4.shape[-2:])
        n4_top = self.fuse54([p4, p5_up_to_p4])
        n4_top = self.refine4(n4_top)

        p5_to_p3 = self.up5to3(p5)
        p5_to_p3 = F.interpolate(p5_to_p3, size=p3.shape[-2:], mode="nearest")

        n4_up_to_p3 = self.up4to3(n4_top, size=p3.shape[-2:])
        n3_top = self.fuse43([p3, n4_up_to_p3, p5_to_p3])
        n3_top = self.refine3(n3_top)

        # bottom-up
        n3_down_to_p4 = self.down3to4(n3_top)
        n4 = self.fuse34([n4_top, n3_down_to_p4])
        n4 = self.rebottom4(n4)

        n3_to_p5 = self.down3to5(n3_top)
        n4_down_to_p5 = self.down4to5(n4)
        n5 = self.fuse45([p5, n4_down_to_p5, n3_to_p5])
        n5 = self.rebottom5(n5)

        o3 = self.out3(n3_top)
        o4 = self.out4(n4)
        o5 = self.out5(n5)
        return [o3, o4, o5]
