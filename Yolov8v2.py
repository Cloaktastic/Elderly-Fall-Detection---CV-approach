# Yolov8v2: Minimal YOLOv8 Model Implementation
# Author: Ultralytics (reconstructed by Copilot)

import torch
import torch.nn as nn

# --- Utility Function ---
def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

# --- Core Modules ---
class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0) for _ in range(n))
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class SPPF(nn.Module):
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
    def forward(self, x):
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))

class Detect(nn.Module):
    def __init__(self, nc=80, ch=(256, 512, 1024)):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.stride = [8, 16, 32]
        self.detect_layers = nn.ModuleList([
            nn.Conv2d(c, (nc + 4), 1) for c in ch
        ])
    def forward(self, x):
        return [layer(f) for layer, f in zip(self.detect_layers, x)]

# --- YOLOv8v2 Model ---
class Yolov8v2(nn.Module):
    def __init__(self, input_channels=3, nc=80):
        super().__init__()
        # Backbone
        self.stem = Conv(input_channels, 64, 3, 2)
        self.conv2 = Conv(64, 128, 3, 2)
        self.c2f_1 = C2f(128, 128, n=3, shortcut=True)
        self.conv3 = Conv(128, 256, 3, 2)
        self.c2f_2 = C2f(256, 256, n=6, shortcut=True)
        self.conv4 = Conv(256, 512, 3, 2)
        self.c2f_3 = C2f(512, 512, n=6, shortcut=True)
        self.conv5 = Conv(512, 1024, 3, 2)
        self.c2f_4 = C2f(1024, 1024, n=3, shortcut=True)
        self.sppf = SPPF(1024, 1024, 5)
        # Head
        self.detect = Detect(nc=nc, ch=(256, 512, 1024))

    def forward(self, x):
        x = self.stem(x)
        x = self.conv2(x)
        x = self.c2f_1(x)
        x = self.conv3(x)
        p3 = self.c2f_2(x)
        x = self.conv4(p3)
        p4 = self.c2f_3(x)
        x = self.conv5(p4)
        x = self.c2f_4(x)
        p5 = self.sppf(x)
        return self.detect([p3, p4, p5])

if __name__ == "__main__":
    model = Yolov8v2(input_channels=3, nc=80)
    x = torch.randn(1, 3, 640, 640)
    y = model(x)
    for i, out in enumerate(y):
        print(f"Output[{i}] shape:", out.shape)
