import math, os, random, cv2, numpy as np, torch, copy
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

### BACKBONE ###

class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=g, bias=False)
        self.batchnorm = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True) if act is True else nn.Identity()
    def forward(self, x):
        return self.act(self.batchnorm(self.conv(x)))

class GhostConv(nn.Module):
    def __init__(self, c_in, c_out, kernel_size=1, dw_size=3, stride=1,
                activation = True):
        super().__init__()
        self.c_mid = c_out // 2
        if self.c_mid < 1:
            self.c_mid = 1
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(c_in, self.c_mid, kernel_size, stride, kernel_size//2, bias=False),
            nn.BatchNorm2d(self.c_mid)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(self.c_mid, self.c_mid, dw_size, 1, dw_size//2, groups=self.c_mid, bias=False),
            nn.BatchNorm2d(self.c_mid),
        )
        
        self.act = nn.ReLU(inplace=True) if activation else nn.Identity()
        self.c_out = c_out

    def forward(self, x):
        x_main = self.conv1(x)
        x_main = self.act(x_main)

        x_ghost = self.conv2(x_main)
        x_ghost = self.act(x_ghost)

        out = torch.cat([x_main, x_ghost], dim= 1)

        if out.shape[1] > self.c_out:
            out = out[:, :self.c_out, :, :]

        return out 

class RGModule(nn.Module):
    def __init__(self, c_in, c_out,
                silu = True, 
                deploy = False, 
                reparam_bn = True, 
                reparam_identity = False
    ):
        super().__init__()
        self.deploy = deploy

        self.main = nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True) if silu else nn.Sequential()
        )
        
        #reparameterization
        c_fusion, bn_fusion = [], []
        if not deploy and reparam_bn:
            c_fusion.append(nn.Identity())
            bn_fusion.append(nn.BatchNorm2d(c_out))
        if not deploy and reparam_identity:
            c_fusion.append(nn.Identity())
            bn_fusion.append(nn.Identity())

        self.c_fusion = nn.Sequential(*c_fusion)
        self.bn_fusion = nn.Sequential(*bn_fusion)

        self.cheap = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, 1, groups=c_out, bias=deploy),
            nn.BatchNorm2d(c_out) if not deploy else nn.Sequential(),
        )

        if deploy:
            self.cheap = self.cheap[0]

        self.silu = nn.SiLU(inplace=True) if silu else nn.Sequential()

    def forward(self, x):
        x1 = self.main(x)
        x2 = self.cheap(x1)
        for conv, bn in zip(self.c_fusion, self.bn_fusion):
            x2 = x2 + bn(conv(x1))
        out = self.silu(x2)

        return out

    def get_equivalent_kernel_bias(self):
        kernel, bias = self._fuse_bn_tensor(self.cheap[0], self.cheap[1])
        for conv, bn in zip(self.fusion_conv, self.fusion_bn):
            kernel, bias = self._fuse_bn_tensor(conv, bn, kernel3x3.shape[0], kernel3x3.device)
            kernel3x3 += self._pad_1x1_to_3x3_tensor(kernel)
            bias3x3 += bias
        return kernel3x3, bias3x3
    
    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1, 1, 1])

    @staticmethod
    def _fuse_bn_tensor(conv, bn, in_channels=None, device=None):
        in_channels = in_channels if in_channels else bn.running_mean.shape[0]
        device = device if device else bn.weight.device
        if isinstance(conv, nn.Conv2d):
            kernel = conv.weight
            assert conv.bias is None
        else:
            assert isinstance(conv, nn.Identity)
            kernel_value = np.zeros((in_channels, 1, 1, 1), dtype=np.float32)
            for i in range(in_channels):
                kernel_value[i, 0, 0, 0] = 1
            kernel = torch.from_numpy(kernel_value).to(device)

        if isinstance(bn, nn.BatchNorm2d):
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps
            std = (running_var + eps).sqrt()
            t = (gamma / std).reshape(-1, 1, 1, 1)
            return kernel * t, beta - running_mean * gamma / std
        assert isinstance(bn, nn.Identity)
        return kernel, torch.zeros(in_channels).to(kernel.device)
    
class RepGhostBottleneck(nn.Module):
    def __init__(self, c_in, c_mid, c_out,
        dw_kernel_size=3,
        stride=1,
        shortcut=True,
        reparam=True,
        reparam_bn=True,
        reparam_identity=False,
        deploy=False,
    ):
        super(RepGhostBottleneck, self).__init__()
        self.stride = stride
        self.enable_shortcut = shortcut
        self.c_in = c_in
        self.c_out = c_out

        # Point-wise expansion
        self.ghost1 = RGModule(c_in // 2, c_mid // 2,
            silu=True,
            reparam_bn=reparam and reparam_bn,
            reparam_identity=reparam and reparam_identity,
            deploy=deploy,
        )

        # Depth-wise convolution
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(c_mid // 2, c_mid // 2, dw_kernel_size,
                stride=stride,
                padding=(dw_kernel_size - 1) // 2,
                groups=c_mid // 2,
                bias=False,
            )
            self.bn_dw = nn.BatchNorm2d(c_mid // 2)


        # Point-wise linear projection
        self.ghost2 = RGModule(c_mid, c_out,
            silu=False,
            reparam_bn=reparam and reparam_bn,
            reparam_identity=reparam and reparam_identity,
            deploy=deploy,
        )

        # shortcut
        if c_in == c_out and self.stride == 1:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_in, dw_kernel_size,
                    stride=stride,
                    padding=(dw_kernel_size - 1) // 2,
                    groups=c_in,
                    bias=False,
                ),
                nn.BatchNorm2d(c_in),
                nn.Conv2d(c_in, c_out, 1, 
                    stride=1,
                    padding=0, 
                    bias=False,
                ),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x):
        residual = x
        split = x.shape[1] // 2
        x1, x2 = x[:, :split, :, :], x[:, split:, :, :]
        # 1st repghost bottleneck
        x1 = self.ghost1(x1)

        # Depth-wise convolution
        if self.stride > 1:
            x = self.conv_dw(x1)
            x = self.bn_dw(x)
        else:
            x = x1


        x = torch.cat([x1, x2], dim=1)

        # 2nd repghost bottleneck
        x = self.ghost2(x)
        if not self.enable_shortcut and self.c_in == self.c_out and self.stride == 1:
            return x
        
        return x + self.shortcut(residual)

class CSRG(nn.Module):
    def __init__(self, c_in, c_out, n=1, shortcut= True):
        super().__init__()
        c_ = int(c_in // 2)
        self.cv1 = GhostConv(c_in, c_, 1, 1)
        self.cv2 = GhostConv(c_in, c_, 1, 1)
        self.cv3 = GhostConv(c_ * 2, c_out, 1)
        self.bottleneck = nn.Sequential(*(RepGhostBottleneck(c_ , c_, c_, shortcut) for _ in range(n)))
                
    def forward(self, x):
        x1 = self.cv1(x)
        x1 = self.bottleneck(x1)
        x2 = self.cv2(x)
        out = self.cv3(torch.cat([x1, x2], dim=1))

        return out
 
class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, inputs):
        b, c, h, w = inputs.size()
        assert c % self.groups == 0 
        
        x = inputs.view(b, self.groups, c // self.groups, h, w)
        x = x.transpose(1, 2).contiguous()

        return x.view(b, c, h, w)

class GSConv(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, p=1, act=True):
        super().__init__()

        m = c_out // 2
        assert c_out % 2 == 0 

        self.pw = nn.Sequential(
            nn.Conv2d(c_in, m, 1, 1, 0, bias=False),
            nn.BatchNorm2d(m),
            nn.SiLU(inplace=True) if act else nn.Identity()
        )

        self.dw = nn.Sequential(
            nn.Conv2d(m, m, k, s, p, groups=m, bias=False),
            nn.BatchNorm2d(m),
            nn.SiLU(inplace=True) if act else nn.Identity()
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(m * 2, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True) if act else nn.Identity()
        )

        self.shuffle = ChannelShuffle(groups=2)

    def forward(self, inputs):
        a = self.pw(inputs)
        b = self.dw(a)
        y = torch.cat([a, b], dim=1)
        y = self.shuffle(y)
        return self.fuse(y)

class GBS(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1):
        super().__init__()
        self.gsconv = GSConv(c_in, c_out, k, s, p, act=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU()
    
    def forward(self, x):
        x = self.gsconv(x)
        x = self.bn(x)
        x = self.act(x)
        return x
    

class Bottleneck(nn.Module):
    def __init__(self, c_in, c_out, shortcut=True):
        super().__init__()
        self.cv1 = Conv(c_in, c_out, k = 3, s = 1, p = 1)
        self.cv2 = Conv(c_out, c_out, k = 3, s = 1, p = 1)
        self.shortcut = shortcut
    def forward(self, x):
        x_in = x
        x = self.cv1(x)
        x = self.cv2(x)
        if self.shortcut:
            x= x + x_in
        return x
    
class C2f(nn.Module):
    def __init__(self, c_in, c_out, n_bottleneck, shortcut=True):
        super().__init__()

        self.cm = c_out // 2
        self.n_bottleneck = n_bottleneck

        self.cv1 = Conv(c_in, c_out, k = 1, s = 1, p = 0)

        self.m = nn.ModuleList([Bottleneck(self.cm, self.cm) for _ in range(n_bottleneck)])

        self.cv2 = Conv((2 + n_bottleneck) * self.cm, c_out, k = 1, s = 1, p = 0)

    def forward(self, inputs):
        x = self.cv1(inputs)
        x1, x2 = x.chunk(2, 1)

        outputs = [x1, x2]

        for i in range(self.n_bottleneck):
            x1 = self.m[i](x1)
            outputs.insert(0, x1)
        
        outputs = torch.cat(outputs, dim=1)
        out = self.cv2(outputs)

        return out

class SPPF(nn.Module):
    def __init__(self, c_in, c_out, k=5):
        super().__init__()
        cm = c_in // 2

        self.cv1 = Conv(c_in, cm, k=1, s=1, p=0)
        self.cv2 = Conv(cm * 4, c_out, k=1, s=1, p=0)

        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2, dilation=1, ceil_mode=False)

    def forward(self, x):
        x = self.cv1(x)

        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)

        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))
    
class Backbone(nn.Module):
    def __init__(self, c_in=3, shortcut=True):
        super().__init__()

        self.stem = Conv(c_in, 64, k=3, s=2, p=1)

        self.conv_1 = Conv(64, 128, k=3, s=2, p=1)
        self.CSRG_1 = CSRG(128, 128, n=6, shortcut=shortcut)

        self.conv_2 = Conv(128, 256, k=3, s=2, p=1)
        self.CSRG_2 = CSRG(256, 256, n=12, shortcut=shortcut)

        self.conv_3 = Conv(256, 512, k=3, s=2, p=1)
        self.CSRG_3 = CSRG(512, 512, n=18, shortcut=shortcut)

        self.conv_4 = Conv(512, 1024, k=3, s=2, p=1)
        self.CSRG_4 = CSRG(1024, 1024, n=6, shortcut=shortcut)

        self.sppf = SPPF(1024, 1024)

    def forward(self, x):
        x = self.stem(x)

        x = self.conv_1(x)
        x = self.CSRG_1(x)

        x = self.conv_2(x)
        out_1 = self.CSRG_2(x)

        x = self.conv_3(out_1)
        out_2 = self.CSRG_3(x)

        x = self.conv_4(out_2)
        x = self.CSRG_4(x)

        out_3 = self.sppf(x)
        return out_1, out_2, out_3

class EMA:
    def __init__(self, model, decay=0.9999, device= None):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.device = device

        for p in self.ema.parameters():
            p.requires_grad_(False)
            
        if device:
            self.ema.to(device)
        

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k], alpha=1 - d)
            else:
                v.copy_(msd[k])
    
    def update_attr(self, model, include=(), exclude=('process_group', 'reducer')):
        for k,v in model.__dict__.items():
            if (len(include) and k not in include) or k.startswith('_') or k in exclude:
                continue
            setattr(self.ema, k, v)

    def state_dict(self):
        return self.ema.state_dict()
    
    def to(self, device):
        self.device = device
        self.ema.to(device)

### NECK ###

class upsample(nn.Module):
    def __init__(self, scale_factor=2, mode='nearest'):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
    def forward(self, x):
        return nn.functional.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)
    
class Neck(nn.Module):
    def __init__(self):
        super().__init__()

        self.latcon1 = Conv(256, 512, k=1, s=1)
        self.latcon2 = Conv(512, 256, k=1, s=1)

        self.w_td1 = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.w_td2 = nn.Parameter(torch.tensor([1.0, 1.0]))

        self.w_bu1 = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.w_bu2 = nn.Parameter(torch.tensor([1.0, 1.0]))

        self.upsample = upsample()

        self.GBS_1 = GBS(512, 512, 3, 1, 1)
        self.GBS_2 = GBS(512, 256, 3, 1, 1)
        self.GBS_3 = GBS(256, 512, 3, 1, 1)
        self.GBS_4 = GBS(512, 512, 3, 1, 1)

        self.conv1 = Conv(256, 256, k=3, s=2)
        self.conv2 = Conv(512, 512, k=3, s=2)

    def _weighted_sum(self, tensors, weights, eps=1e-4):
        w = torch.relu(weights)
        w = w / (torch.sum(w) + eps)
        return sum(w[i] * t for i, t in enumerate(tensors))
    
    def forward(self, in_1, in_2, in_3):
        td2 = self._weighted_sum([in_2, self.upsample(in_3)], self.w_td2)
        res_2 = self.GBS_1(td2)

        td1 = self._weighted_sum([self.latcon1(in_1), self.upsample(res_2)], self.w_td1)
        out_1 = self.GBS_2(td1)

        bu1 = self._weighted_sum([self.conv1(out_1), self.latcon2(res_2)], self.w_bu1)
        out_2 = self.GBS_3(bu1)

        bu2 = self._weighted_sum([self.conv2(out_2), in_3], self.w_bu2)
        out_3 = self.GBS_4(bu2)

        return out_1, out_2, out_3
    
### HEAD ###

class DFL(nn.Module):
    def __init__(self, c = 16):
        super().__init__()
        self.c = c
        self.conv = nn.Conv2d(c, 1, kernel_size=1, bias=False)
        self.conv.weight.requires_grad_(False)
        
        x = torch.arange(c, dtype=torch.float32).view(1, c, 1, 1)
        self.conv.weight.data.copy_(x)
        self.conv.requires_grad_(False)

    
    def forward(self, x):
        b, c, a = x.shape
        x=x.view(b, 4, self.c, a).transpose(1, 2)

        x=x.softmax(1)
        x=self.conv(x)
        return x.view(b, 4, a)
    
class Head(nn.Module):
    def __init__(self, c = 16, n_class = 80):
        super().__init__()
        self.c = c
        self.coords = self.c*4
        self.nc = n_class
        self.no=self.coords + self.nc

        self.stride = torch.tensor([8., 16., 32.])

        self.box = nn.ModuleList([
            nn.Sequential(
                Conv(256, self.coords, k=3, s=1, p=1),
                Conv(self.coords, self.coords, k=3, s=1, p=1),
                nn.Conv2d(self.coords, self.coords, kernel_size=1, stride=1)
            ) for _ in range(3)
        ])

        self.cls = nn.ModuleList([
            nn.Sequential(
                Conv(256, 256, k=3, s=1, p=1),
                nn.Conv2d(256, self.nc, kernel_size=1)
            ) for _ in range(3)
        ])


        self.dfl = DFL()
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.out_channels == self.nc:
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, -2.0)
                    
    def forward(self, inputs):
        inputs = list(inputs)
        for i in range(len(self.box)):
            box = self.box[i](inputs[i])
            cls = self.cls[i](inputs[i])
            inputs[i] = torch.cat((box, cls), dim=1)
 
        if self.training:
            return inputs
        
        anchors, strides = (i.transpose(0, 1) for i in self.make_anchors(inputs, self.stride))

        x = torch.cat([i.view(inputs[0].shape[0], self.no, -1) for i in inputs], dim=2)

        box, cls = x.split(split_size=(4 * self.c, self.nc), dim=1)

        a, b = self.dfl(box).chunk(2, 1)
        a = anchors.unsqueeze(0) - a
        b = anchors.unsqueeze(0) + b
        box = torch.cat(tensors=((a + b) / 2, b - a), dim=1)

        return torch.cat(tensors = (box * strides, cls.sigmoid()), dim=1)
    
    def make_anchors(self, inputs, strides, offset = 0.5):
        assert inputs is not None
        anchor_tensor, stride_tensor = [], []
        dtype, device = inputs[0].dtype, inputs[0].device
        for i, stride in enumerate(self.stride):
            _, _, h, w = inputs[i].shape
            yv, xv = torch.meshgrid(torch.arange(h, device=device), 
                                    torch.arange(w, device=device)
            )

            grid = torch.stack((xv, yv), -1).view(-1, 2)
            anchor_tensor.append(grid)
            stride_tensor.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))
        
        return torch.cat(anchor_tensor), torch.cat(stride_tensor)

###LOSS##
def decode_head_outputs_as_xywh(head_outputs, head_module):
    """
    Compatible decoder for both:
      - training outputs: head_outputs is list/tuple of 3 tensors (B, no, H, W)
      - eval outputs: head_outputs is a single decoded tensor (B, 4+nc, N)
    Returns:
      - boxes_per_image: list length B of tensors [N,4] (cx,cy,w,h) in pixel units
      - cls_per_image: list length B of tensors [N, nc] (scores, already sigmoided if from eval)
      - strides: tensor [N] if available (for training/raw outputs), otherwise None
    """

    # basic params
    c = head_module.c
    nc = head_module.nc

    # --- Case A: eval-style already-decoded tensor (B, 4+nc, N) ---
    if isinstance(head_outputs, torch.Tensor):
        x = head_outputs
        B = x.shape[0]
        # if channel count equals 4+nc, treat as already-decoded
        if x.ndim == 3 and x.shape[1] == 4 + nc:
            # box_raw: (B,4,N), cls_raw: (B,nc,N)
            box_raw = x[:, :4, :]
            cls_raw = x[:, 4:, :]

            # permute to (B, N, 4) and (B, N, nc)
            boxes_per_image = [box_raw[i].permute(1, 0).contiguous() for i in range(B)]
            cls_per_image = [cls_raw[i].permute(1, 0).contiguous() for i in range(B)]

            return boxes_per_image, cls_per_image, None
        else:
            # If it's a tensor but not in the compact eval form, try to adapt by transposing
            # (for safety) into the expected list-of-scales format below.
            # e.g., sometimes shape could be (B, no, N) -> we treat as single-scale list
            if x.ndim == 3 and x.shape[1] == (4 * c + nc):
                # convert to shape (B, no, N) -> keep as single element in list for downstream logic
                head_outputs = [x]
            else:
                raise RuntimeError(f"Unexpected tensor shape for head_outputs: {x.shape}")

    # --- At this point, head_outputs should be a list/tuple of per-scale feature maps ---
    if isinstance(head_outputs, (list, tuple)):
        B = head_outputs[0].shape[0]
        no = head_outputs[0].shape[1]
        device = head_outputs[0].device

        # flatten per-scale and concat along cell dimension
        x = torch.cat([o.view(B, no, -1) for o in head_outputs], dim=2)  # (B, no, total_cells)

        # safety: ensure channels axis equals expected (4*c + nc)
        expected_channels = 4 * c + nc
        if x.shape[1] != expected_channels:
            # If something odd happened, try to reshape to expected channels
            try:
                x = x.view(B, expected_channels, -1)
            except Exception:
                raise RuntimeError(f"Unexpected concatenated tensor shape {x.shape}; expected channels {expected_channels}")

        # split and DFL conversion like Head.forward() eval branch
        box_raw, cls_raw = x.split(split_size=(4 * c, nc), dim=1)  # shapes (B,4c,N), (B,nc,N)

        # DFL conversion (head_module.dfl maps (B,4*c,N) -> (B,4,N))
        dfl_out = head_module.dfl(box_raw)  # (B,4,N)
        # interpret dfl_out as two points a,b per cell
        dfl = dfl_out.view(B, 2, 2, -1)  # (B, 2(a/b), 2(x/y), N)
        a = dfl[:, 0, :, :].permute(0, 2, 1)  # (B, N, 2)
        b = dfl[:, 1, :, :].permute(0, 2, 1)  # (B, N, 2)

        # anchors and strides
        anchors, strides = head_module.make_anchors(head_outputs, head_module.stride)
        anchors = anchors.to(device)
        strides = strides.to(device)
        anchors_xy = anchors.unsqueeze(0)  # (1, N, 2)

        a = anchors_xy - 0.5 + torch.sigmoid(a) * 1.0
        b = anchors_xy + 0.5 + torch.sigmoid(b) * 1.0        
        cxcy = (a + b) / 2.0
        wh = (b - a)

        # multiply by strides to get pixel coords
        strides_xy = strides.unsqueeze(0)  # (1, N, 1)
        cxcy = cxcy * strides_xy
        wh = wh * strides_xy

        boxes_cxcywh = torch.cat([cxcy, wh], dim=2)  # (B, N, 4)
        cls_scores = cls_raw.permute(0, 2, 1)  # (B, N, nc)

        boxes_per_image = [boxes_cxcywh[i].contiguous() for i in range(B)]
        cls_per_image = [cls_scores[i].contiguous() for i in range(B)]

        return boxes_per_image, cls_per_image, strides.squeeze(1)

    # fallback
    raise RuntimeError("decode_head_outputs_as_xywh got unsupported head_outputs type/shape.")
# ---------------------------
# 3) Convert bbox formats
# ---------------------------
def coco_bbox_to_cxcywh(bbox, img_w, img_h):
    """
    Input bbox: COCO bbox (x_top_left, y_top_left, width, height)
    If values <=1.0, they will be assumed normalized [0,1] and scaled to img size.
    Returns: cx, cy, w, h in pixels (tensor shape [4])
    """
    x, y, w, h = bbox
    if max(x, y, w, h) <= 1.0:
        # normalized: assume values are relative to width/height
        x = x * img_w
        w = w * img_w
        y = y * img_h
        h = h * img_h
    # convert top-left to center
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    return torch.tensor([cx, cy, w, h], dtype=torch.float32)

def cxcywh_to_xyxy(boxes):
    # boxes: [N,4] cx,cy,w,h -> x1,y1,x2,y2
    cx, cy, w, h = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=1)

# ---------------------------
# 4) Match GT -> nearest predicted box (per image)
# ---------------------------
def compute_iou_matrix(boxes1_xyxy, boxes2_xyxy):
    """Compute IoU matrix between two sets of boxes (xyxy)."""
    if boxes1_xyxy.numel() == 0 or boxes2_xyxy.numel() == 0:
        return torch.zeros((boxes1_xyxy.size(0), boxes2_xyxy.size(0)))
    a = boxes1_xyxy
    b = boxes2_xyxy
    inter_x1 = torch.max(a[:, None, 0], b[:, 0])
    inter_y1 = torch.max(a[:, None, 1], b[:, 1])
    inter_x2 = torch.min(a[:, None, 2], b[:, 2])
    inter_y2 = torch.min(a[:, None, 3], b[:, 3])
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b - inter
    return inter / (union + 1e-9)

def match_gt_to_preds(pred_boxes, gt_boxes, top_k=1):

    """
    boxes_pred_cxcywh: (Npred,4)
    boxes_gt_cxcywh: (Ng,4)
    returns:
      - matched_pred_indices: [Ng] indices into preds (long tensor)
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return []
    
    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)  # (N_pred, N_gt)
    matches = []
    for gi in range(iou_mat.shape[1]):  # for each GT
        ious = iou_mat[:, gi]
        best_pred = torch.argmax(ious).item()
        if ious[best_pred] >= 0.4:
            matches.append(best_pred)
        else:
            matches.append(-1)
            
    return matches

class WIoULoss(nn.Module):
    def __init__(self, reduction='mean', version='v3'):
        super().__init__()
        self.reduction = reduction
        self.version = version

    def bbox_iou(self, boxes1, boxes2, eps=1e-7):
        # boxes: [N,4] in xyxy format
        x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
        area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
        union = (area1 + area2 - inter).clamp(min=eps)
        return (inter / union).clamp(0, 1)

    def forward(self, pred_xyxy, target_xyxy):
        """
        pred_xyxy, target_xyxy: [N,4] (x1,y1,x2,y2) in pixels
        """
        if pred_xyxy.numel() == 0 or target_xyxy.numel() == 0:
            return torch.tensor(0.0, device=pred_xyxy.device, requires_grad=True)
        
        iou = self.bbox_iou(pred_xyxy, target_xyxy)
        iou = torch.nan_to_num(iou, nan=0.0, posinf=1.0, neginf=0.0)

        if self.version == 'v1':
            weight = 1 - iou
        elif self.version == 'v2':
            weight = torch.exp(1 - iou) - 1
        else:  # v3
            if iou.numel() > 1:
                std = iou.std(unbiased=False)
                if not torch.isfinite(std):  # handle NaN/inf std
                    std = torch.tensor(0.0, device=iou.device)
                u = (iou - iou.mean()) / (std + 1e-6)
            else:
                u = torch.zeros_like(iou)
            u = torch.nan_to_num(u, nan=0.0)
            weight = torch.exp(-0.5 * u ** 2)

        loss = (1 - iou) * weight
        loss = torch.nan_to_num(loss, nan=0.0, posinf=1.0, neginf=0.0)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

class YOLOlfd_test(nn.Module):
    def __init__(self, use_ema = True, ema_decay = 0.9999, device= None):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck()
        self.head = Head()

        ## EMA ##
        self.use_ema = use_ema
        self.ema = EMA(self, decay=ema_decay, device=device) if use_ema else None
    
    def forward(self, inputs):
        x = self.backbone(inputs)
        x = self.neck(x[0], x[1], x[2])
        return x

    ## EMA ##
    def update_ema(self):
        if self.use_ema and self.ema is not None:
            self.ema.update(self)
        
    def ema_model(self):
        if self.use_ema and self.ema is not None:
            return self.ema.ema 
        return self 



