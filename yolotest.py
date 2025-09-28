import math, os, random, cv2, numpy as np, torch
import torch.nn as nn
from ultralytics import YOLO

### BACKBONE ###

class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=g, bias=False)
        self.batchnorm = nn.BatchNorm2d(c_out, eps=0.001, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act is True else nn.Identity()
    def forward(self, x):
        return self.act(self.batchnorm(self.conv(x)))
    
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
        self.c2f_1 = C2f(128, 128, n_bottleneck=3, shortcut=shortcut)

        self.conv_2 = Conv(128, 256, k=3, s=2, p=1)
        self.c2f_2 = C2f(256, 256, n_bottleneck=6, shortcut=shortcut)

        self.conv_3 = Conv(256, 512, k=3, s=2, p=1)
        self.c2f_3 = C2f(512, 512, n_bottleneck=6, shortcut=shortcut)

        self.conv_4 = Conv(512, 512, k=3, s=2, p=1)
        self.c2f_4 = C2f(512, 512, n_bottleneck=3, shortcut=shortcut)

        self.sppf = SPPF(512, 512)

    def forward(self, x):
        x = self.stem(x)

        x = self.conv_1(x)
        x = self.c2f_1(x)

        x = self.conv_2(x)
        out_1 = self.c2f_2(x)

        x = self.conv_3(out_1)
        out_2 = self.c2f_3(x)

        x = self.conv_4(out_2)
        x = self.c2f_4(x)

        out_3 = self.sppf(x)

        return out_1, out_2, out_3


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

        self.upsample = upsample()

        self.c2f_1 = C2f(1024, 512, n_bottleneck=3, shortcut=False)
        self.c2f_2 = C2f(768, 256, n_bottleneck=3, shortcut=False)
        self.c2f_3 = C2f(768, 512, n_bottleneck=3, shortcut=False)
        self.c2f_4 = C2f(1024, 512, n_bottleneck=3, shortcut=False)

        self.conv1 = Conv(256, 256, k=3, s=2, p=1)
        self.conv2 = Conv(512, 512, k=3, s=2, p=1)

    def forward(self, in_1, in_2, in_3):
        res_1 = in_3

        x = self.upsample(in_3)
        x = torch.concat([x, in_2],dim=1)
        
        res_2 = self.c2f_1(x)

        x = self.upsample(res_2)
        x = torch.concat([x, in_1], dim=1)
        out_1 = self.c2f_2(x)

        x = self.conv1(out_1)
        x = torch.concat([x, res_2], dim=1)
        out_2 = self.c2f_3(x)

        x = self.conv2(out_2)
        x = torch.concat([x, res_1], dim=1)
        out_3 = self.c2f_4(x)

        return out_1, out_2, out_3
    

### HEAD ###

class DFL(nn.Module):
    def __init__(self, c = 16):
        super().__init__()
        self.c = c
        self.conv = nn.Conv2d(c, 1, kernel_size=1, bias=False).requires_grad_(False)
        
        x = torch.arange(c, dtype=torch.float32).view(1, c, 1, 1)
        self.conv.weight.data[:]= torch.nn.Parameter(x)

    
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

        self.stride = torch.zeros(3)

        self.box = nn.ModuleList([
            nn.Sequential(
            Conv(256, self.coords, k=3, s=1, p=1),
            Conv(self.coords, self.coords, k=3, s=1, p=1),
            nn.Conv2d(self.coords, self.coords, kernel_size=1, stride=1)
            ),
            nn.Sequential(
            Conv(512, self.coords, k=3, s=1, p=1),
            Conv(self.coords, self.coords, k=3, s=1, p=1),
            nn.Conv2d(self.coords, self.coords, kernel_size=1, stride=1)
            ),
            nn.Sequential(
            Conv(512, self.coords, k=3, s=1, p=1),
            Conv(self.coords, self.coords, k=3, s=1, p=1),
            nn.Conv2d(self.coords, self.coords, kernel_size=1, stride=1)
            )
        ])

        self.cls = nn.ModuleList([
            nn.Sequential(
            Conv(256, self.nc, k=3, s=1, p=1),
            Conv(self.nc, self.nc, k=3, s=1, p=1),
            nn.Conv2d(self.nc, self.nc, kernel_size=1, stride=1)
            ),
            nn.Sequential(
            Conv(512, self.nc, k=3, s=1, p=1),
            Conv(self.nc, self.nc, k=3, s=1, p=1),
            nn.Conv2d(self.nc, self.nc, kernel_size=1, stride=1)
            ),
            nn.Sequential(
            Conv(512, self.nc, k=3, s=1, p=1),
            Conv(self.nc, self.nc, k=3, s=1, p=1),
            nn.Conv2d(self.nc, self.nc, kernel_size=1, stride=1)
            )
        ])

        self.dfl = DFL()

    def forward(self, inputs):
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
            yv, xv = torch.meshgrid([torch.arange(h, device=device), torch.arange(w, device=device)], indexing='ij')

            grid = torch.stack((xv, yv), -1).view(-1, 2)
            anchor_tensor.append(grid)
            stride_tensor.append(torch.full((h * w), stride, dtype=dtype, device=device))
        
        return torch.cat(anchor_tensor), torch.cat(stride_tensor)



class YOLOv8_test(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck()
        self.head = Head()

    def forward(self, inputs):
        x = self.backbone(inputs)
        x = self.neck(x[0], x[1], x[2])
        return self.head(list(x))
    
model = YOLOv8_test()
print(f"{sum(p.numel() for p in model.parameters())/1e6} million parameters")
print(model)