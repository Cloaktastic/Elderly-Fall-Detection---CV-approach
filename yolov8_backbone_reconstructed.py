
# =============================
#   YOLOv8 Minimal Model Code
# =============================

import torch
import torch.nn as nn

# --- Concat Module ---
class Concat(nn.Module):
    """Concatenate a list of tensors along a given dimension."""
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
    def forward(self, inputs):
        return torch.cat(inputs, self.dim)

# --- Detect Head (Minimal) ---
class Detect(nn.Module):
    """Minimal YOLOv8 Detect head for demonstration (not for production use)."""
    def __init__(self, nc=80, ch=(256, 512, 1024)):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.stride = [8, 16, 32]  # typical YOLO strides
        self.detect_layers = nn.ModuleList([
            nn.Conv2d(c, (nc + 4), 1) for c in ch  # 4 for bbox, nc for classes
        ])
    def forward(self, x):
        # x: list of feature maps from different scales
        return [layer(f) for layer, f in zip(self.detect_layers, x)]

# --- YOLOv8 Head Structure (YAML style as Python list) ---
yolov8_head = [
    [-1, 1, nn.Upsample, [None, 2, "nearest"]],
    [[-1, 6], 1, Concat, [1]],
    [-1, 3, C2f, [512]],

    [-1, 1, nn.Upsample, [None, 2, "nearest"]],
    [[-1, 4], 1, Concat, [1]],
    [-1, 3, C2f, [256]],

    [-1, 1, Conv, [256, 3, 2]],
    [[-1, 12], 1, Concat, [1]],
    [-1, 3, C2f, [512]],

    [-1, 1, Conv, [512, 3, 2]],
    [[-1, 9], 1, Concat, [1]],
    [-1, 3, C2f, [1024]],

    [[15, 18, 21], 1, Detect, [80]],  # 80 classes by default
]

# --- Model Builder for Backbone + Head ---
def build_yolov8_full(input_channels=3, nc=80):
    """
    Build the YOLOv8 backbone + head as a nn.Module.
    Returns a model that outputs the detection head outputs.
    """
    class YOLOv8Full(nn.Module):
        def __init__(self, input_channels, nc):
            super().__init__()
            self.backbone = build_yolov8_backbone(input_channels)
            # Feature map channels after backbone for P3, P4, P5
            self.neck = nn.ModuleList([
                nn.Identity(),  # Placeholder for backbone output
            ])
            # For simplicity, we will only use the last three outputs as P3, P4, P5
            self.head = nn.ModuleList([
                Detect(nc=nc, ch=(256, 512, 1024))
            ])
        def forward(self, x):
            # Forward through backbone
            y = self.backbone(x)
            # For demonstration, create fake P3, P4, P5 from y
            # In real YOLOv8, these are taken from intermediate layers
            p3 = nn.functional.interpolate(y, scale_factor=4, mode="nearest")  # 80x80
            p4 = nn.functional.interpolate(y, scale_factor=2, mode="nearest")  # 40x40
            p5 = y  # 20x20
            head_out = self.head[0]([p3, p4, p5])
            return head_out
    return YOLOv8Full(input_channels, nc)

# =============================
#   YOLOv8 Minimal Model Code
# =============================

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
    """Standard convolution module with batch normalization and activation."""
    default_act = nn.SiLU()
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    """Standard bottleneck."""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""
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
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5/8."""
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

class Concat(nn.Module):
    """Concatenate a list of tensors along a given dimension."""
    def __init__(self, dim=1):
        super().__init__()
        self.dim = dim
    def forward(self, inputs):
        return torch.cat(inputs, self.dim)

# --- YOLOv8 Backbone Structure (YAML style as Python list) ---
yolov8_backbone = [
    [-1, 1, 'Conv', [64, 3, 2]],
    [-1, 1, 'Conv', [128, 3, 2]],
    [-1, 3, 'C2f', [128, True]],
    [-1, 1, 'Conv', [256, 3, 2]],
    [-1, 6, 'C2f', [256, True]],
    [-1, 1, 'Conv', [512, 3, 2]],
    [-1, 6, 'C2f', [512, True]],
    [-1, 1, 'Conv', [1024, 3, 2]],
    [-1, 3, 'C2f', [1024, True]],
    [-1, 1, 'SPPF', [1024, 5]],
]

# --- YOLOv8 Head Structure (YAML style as Python list) ---
yolov8_head = [
    [-1, 1, nn.Upsample, [None, 2, "nearest"]],
    [[-1, 6], 1, Concat, [1]],
    [-1, 3, C2f, [512]],

    [-1, 1, nn.Upsample, [None, 2, "nearest"]],
    [[-1, 4], 1, Concat, [1]],
    [-1, 3, C2f, [256]],

    [-1, 1, Conv, [256, 3, 2]],
    [[-1, 12], 1, Concat, [1]],
    [-1, 3, C2f, [512]],

    [-1, 1, Conv, [512, 3, 2]],
    [[-1, 9], 1, Concat, [1]],
    [-1, 3, C2f, [1024]],

    [[15, 18, 21], 1, 'Detect', [80]],  # 80 classes by default
]

# --- Minimal Detect Head ---
class Detect(nn.Module):
    """Minimal YOLOv8 Detect head for demonstration (not for production use)."""
    def __init__(self, nc=80, ch=(256, 512, 1024)):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.stride = [8, 16, 32]  # typical YOLO strides
        self.detect_layers = nn.ModuleList([
            nn.Conv2d(c, (nc + 4), 1) for c in ch  # 4 for bbox, nc for classes
        ])
    def forward(self, x):
        # x: list of feature maps from different scales
        return [layer(f) for layer, f in zip(self.detect_layers, x)]

# --- Model Builder for Backbone + Head ---
def build_yolov8_full(input_channels=3, nc=80):
    """
    Build the YOLOv8 backbone + head as a nn.Module.
    Returns a model that outputs the detection head outputs.
    """
    class YOLOv8Full(nn.Module):
        def __init__(self, input_channels, nc):
            super().__init__()
            # Define backbone layers individually to allow feature extraction
            self.stem = Conv(3, 64, 3, 2)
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
            # Backbone forward, saving intermediate outputs for P3, P4, P5
            x = self.stem(x)         # 64, 320x320
            x = self.conv2(x)        # 128, 160x160
            x = self.c2f_1(x)        # 128, 160x160
            x = self.conv3(x)        # 256, 80x80
            p3 = self.c2f_2(x)       # 256, 80x80 (P3)
            x = self.conv4(p3)       # 512, 40x40
            p4 = self.c2f_3(x)       # 512, 40x40 (P4)
            x = self.conv5(p4)       # 1024, 20x20
            x = self.c2f_4(x)        # 1024, 20x20
            p5 = self.sppf(x)        # 1024, 20x20 (P5)
            return self.detect([p3, p4, p5])
    return YOLOv8Full(input_channels, nc)


if __name__ == "__main__":
    # Test the YOLOv8 full model with random input
    model = build_yolov8_full(input_channels=3, nc=80)
    x = torch.randn(1, 3, 640, 640)
    y = model(x)
    for i, out in enumerate(y):
        print(f"Output[{i}] shape:", out.shape)
