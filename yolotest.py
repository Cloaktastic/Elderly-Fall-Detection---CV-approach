import math, os, random, cv2, numpy as np, torch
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

class RGConv(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, r=2, act=True):
        super().__init__()
        c_intrinsic = int(c_out / r)
        c_ghost = c_out - c_intrinsic

        self.main_conv = nn.Sequential(
            nn.Conv2d(c_in, c_intrinsic, k, s, k//2, bias=False),
            nn.BatchNorm2d(c_intrinsic),
            nn.ReLU(inplace=True) if act else nn.Identity()
        )

        self.cheap_conv = nn.Sequential(
            nn.Conv2d(c_intrinsic, c_ghost, 3, 1, 1, groups=c_intrinsic, bias=False),
            nn.BatchNorm2d(c_ghost),
            nn.ReLU(inplace=True) if act else nn.Identity()
        )

    def forward(self, x):
        x1 = self.main_conv(x)
        x2 = self.cheap_conv(x1)
        return torch.cat([x1, x2], dim=1)
    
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
    def __init__(self, c_in, c_out, k=3, s=1, p=1, act=True):
        super().__init__()

        m = c_out // 2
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
    
class CSRG(nn.Module):
    def __init__(self, c_in, c_out, n_splits=2, r=2, shortcut=True):
        super().__init__()
        assert c_in % n_splits == 0, "Input channels must be divisible by number of splits"
        self.num_splits = n_splits
        self.shortcut = shortcut and (c_in == c_out)
        
        self.m = nn.ModuleList([
            RGConv(c_in // n_splits, c_out // n_splits,r=r)
            for _ in range(n_splits) 
        ])

        self.fuse = nn.Conv2d(c_out, c_out, kernel_size=1, stride=1, padding=0, bias=False)

        self.proj = None
        if not self.shortcut:
            self.proj = nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, bias=False)


    def forward(self, inputs):
        splits = torch.chunk(inputs, self.num_splits, dim=1)
        outputs = [m(s) for m, s in zip(self.m, splits)]
        outputs = torch.cat(outputs, dim=1)
        outputs = self.fuse(outputs)

        if self.shortcut:
            outputs = outputs + inputs
        elif self.proj is not None:
            outputs = outputs + self.proj(inputs)

        return outputs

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
        self.CSRG_1 = nn.Sequential(
            *[CSRG(128, 128, n_splits=2) for _ in range(6)]
        )

        self.conv_2 = Conv(128, 256, k=3, s=2, p=1)
        self.CSRG_2 = nn.Sequential(
            *[CSRG(256, 256, n_splits=2) for _ in range(12)]
        )

        self.conv_3 = Conv(256, 512, k=3, s=2, p=1)
        self.CSRG_3 = nn.Sequential(
            *[CSRG(512, 512, n_splits=2) for _ in range(18)] 
        )

        self.conv_4 = Conv(512, 512, k=3, s=2, p=1)
        self.CSRG_4 = nn.Sequential(
            *[CSRG(512, 512, n_splits=2) for _ in range(6)]
        )

        self.sppf = SPPF(512, 512)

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
        self.ema = self._clone_model(model)
        self.ema.eval()
        self.decay = decay
        self.device = device
        if device:
            self.ema.to(device)
        
    def _clone_model(self, model):
        ema = type(model)()

        ema.load_state_dict(model.state_dict(), strict=True)
        for p in ema.parameters():
            p.requires_grad_(False) 
        return ema

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k], alpha=1 - d)
            else:
                v.copy_(msd[k])
    
    def state_dict(self):
        return self.ema.state_dict()
    
    def to(self, device):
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

        self.latcon1 = RGConv(256, 512, k=1, s=1)
        self.latcon2 = RGConv(512, 256, k=1, s=1)

        self.w_td1 = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.w_td2 = nn.Parameter(torch.tensor([1.0, 1.0]))

        self.w_bu1 = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.w_bu2 = nn.Parameter(torch.tensor([1.0, 1.0]))

        self.upsample = upsample()

        self.CSRG_1 = CSRG(512, 512, n_splits=2)
        self.CSRG_2 = CSRG(512, 256, n_splits=2)
        self.CSRG_3 = CSRG(256, 512, n_splits=2)
        self.CSRG_4 = CSRG(512, 512, n_splits=2)

        self.conv1 = RGConv(256, 256, k=3, s=2)
        self.conv2 = RGConv(512, 512, k=3, s=2)

    def _weighted_sum(self, tensors, weights, eps=1e-4):
        w = torch.relu(weights)
        w = w / (torch.sum(w) + eps)
        return sum(w[i] * t for i, t in enumerate(tensors))
    
    def forward(self, in_1, in_2, in_3):
        td2 = self._weighted_sum([in_2, self.upsample(in_3)], self.w_td2)
        res_2 = self.CSRG_1(td2)

        td1 = self._weighted_sum([self.latcon1(in_1), self.upsample(res_2)], self.w_td1)
        out_1 = self.CSRG_2(td1)

        bu1 = self._weighted_sum([self.conv1(out_1), self.latcon2(res_2)], self.w_bu1)
        out_2 = self.CSRG_3(bu1)

        bu2 = self._weighted_sum([self.conv2(out_2), in_3], self.w_bu2)
        out_3 = self.CSRG_4(bu2)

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

        self.stride = torch.tensor([8., 16., 32.])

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
            yv, xv = torch.meshgrid([torch.arange(h, device=device), 
                                     torch.arange(w, device=device)], 
                                     indexing='ij')

            grid = torch.stack((xv, yv), -1).view(-1, 2)
            anchor_tensor.append(grid)
            stride_tensor.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))
        
        return torch.cat(anchor_tensor), torch.cat(stride_tensor)

###LOSS##
class IWIoULoss(nn.Module):
    def __init__(self, scales=(0.8, 1.0, 1.2), alpha=1.5, delta=1.0, reduction='mean'):

        super().__init__()
        self.scales = scales
        self.alpha = alpha
        self.delta = delta
        self.reduction = reduction
        self.eps = 1e-7

    # --- helper functions ---
    def cxcywh_to_x1y1x2y2(self, box):
        cx, cy, w, h = box.unbind(-1)
        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h
        return torch.stack([x1, y1, x2, y2], dim=-1)

    def pairwise_iou(self, pred, gt):
        x1 = torch.max(pred[..., 0], gt[..., 0])
        y1 = torch.max(pred[..., 1], gt[..., 1])
        x2 = torch.min(pred[..., 2], gt[..., 2])
        y2 = torch.min(pred[..., 3], gt[..., 3])

        inter_w = (x2 - x1).clamp(min=0)
        inter_h = (y2 - y1).clamp(min=0)
        inter = inter_w * inter_h

        area_p = (pred[..., 2] - pred[..., 0]).clamp(min=0) * \
                 (pred[..., 3] - pred[..., 1]).clamp(min=0)
        area_g = (gt[..., 2] - gt[..., 0]).clamp(min=0) * \
                 (gt[..., 3] - gt[..., 1]).clamp(min=0)

        union = (area_p + area_g - inter).clamp(min=self.eps)
        return inter / union

    def enclosing_wh(self, pred, gt):
        x_min = torch.min(pred[..., 0], gt[..., 0])
        y_min = torch.min(pred[..., 1], gt[..., 1])
        x_max = torch.max(pred[..., 2], gt[..., 2])
        y_max = torch.max(pred[..., 3], gt[..., 3])
        Wg = (x_max - x_min).clamp(min=self.eps)
        Hg = (y_max - y_min).clamp(min=self.eps)
        return Wg, Hg

    # --- main forward ---
    def forward(self, pred_boxes, gt_boxes):
        """
        pred_boxes, gt_boxes: (N,4) tensors in (cx,cy,w,h)
        """
        assert pred_boxes.shape == gt_boxes.shape

        p_x = self.cxcywh_to_x1y1x2y2(pred_boxes)
        g_x = self.cxcywh_to_x1y1x2y2(gt_boxes)

        # IoU and IoU loss
        iou = self.pairwise_iou(p_x, g_x).clamp(0, 1)
        L_iou = (1.0 - iou).clamp(0, 1)

        # distance attention R
        px_cx, px_cy, pw, ph = pred_boxes.unbind(-1)
        gx_cx, gx_cy, gw, gh = gt_boxes.unbind(-1)
        center_sq = (px_cx - gx_cx) ** 2 + (px_cy - gx_cy) ** 2
        Wg, Hg = self.enclosing_wh(p_x, g_x)
        denom = (Wg ** 2 + Hg ** 2).clamp(min=self.eps)
        R_WIoU = torch.exp(- center_sq / denom)

        # shape difference term
        a = (pw - gw) / (gw + self.eps)
        b = (ph - gh) / (gh + self.eps)
        shape_term = torch.sqrt(a ** 2 + b ** 2 + self.eps)

        # WIoU v1
        L_wiou_v1 = R_WIoU * L_iou * shape_term

        # dynamic gain (WIoU v3)
        with torch.no_grad():
            L_iou_star = torch.mean(L_iou)
        beta = (L_iou_star / (L_iou + self.eps)).clamp(min=0.0)
        r_denom = self.delta * (self.alpha ** (beta - self.delta))
        r = beta / (r_denom + self.eps)
        L_wiou_v3 = r * L_wiou_v1

        # Inner-IoU
        ious_inner = []
        for s in self.scales:
            pw_s = pw * float(s)
            ph_s = ph * float(s)
            pred_s = torch.stack([px_cx, px_cy, pw_s, ph_s], dim=-1)
            pred_s_xy = self.cxcywh_to_x1y1x2y2(pred_s)
            iou_s = self.pairwise_iou(pred_s_xy, g_x)
            ious_inner.append(iou_s)
        IoU_inner = torch.stack(ious_inner, dim=0).mean(dim=0).clamp(0, 1)

        # final loss
        L_final = L_wiou_v3 + iou - IoU_inner

        if self.reduction == 'mean':
            return L_final.mean()
        elif self.reduction == 'sum':
            return L_final.sum()
        else:
            return L_final



class YOLOlfd_test(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck()
        self.head = Head()

    def forward(self, inputs):
        x = self.backbone(inputs)
        x = self.neck(x[0], x[1], x[2])
        return x
    


###Testing###
from ultralytics import YOLO
from torchvision.datasets import CocoDetection
from torchvision import transforms


### Param check
# model_yolov8 = YOLO("yolov8l.pt")
# model_yololfd = YOLOlfd_test()
# total_params = sum(p.numel() for p in model_yolov8.parameters())
# print(f"Total parameters v8 : {total_params/1e6:.2f}M")

# total_params = sum(p.numel() for p in model_yololfd.parameters())
# print(f"Total parameters lfd : {total_params/1e6:.2f}M")
##


### Loss test
# pred = torch.tensor([[50.,50.,40.,60.],
#                      [30.,30.,10.,12.],
#                      [80.,80.,20.,20.]])
# gt   = torch.tensor([[52.,52.,38.,58.],
#                      [32.,29.,11.,13.],
#                      [81.,82.,22.,22.]])

# criterion = IWIoULoss()
# loss = criterion(pred, gt)
# print("IWIoU loss:", loss.item())
##