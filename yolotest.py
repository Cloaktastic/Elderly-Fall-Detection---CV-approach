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

###LOSS###

def xywh2xyxy(x):
    y = x.clone()
    y[:, 0] = x[:, 0] - x[:, 2] / 2  
    y[:, 1] = x[:, 1] - x[:, 3] / 2  
    y[:, 2] = x[:, 0] + x[:, 2] / 2  
    y[:, 3] = x[:, 1] + x[:, 3] / 2  
    return y

class InnerWIoU(nn.Module):
    def __init__(self, gamma = 2.0, reduction = 'mean', eps=1e-7):
        super().__init__()
        self.gamma = gamma          #strength of the inner weight
        self.reduction = reduction
        self.eps = eps              #numerical stability

    def forward(self, pred, target):
        #convert to the correct format
        pred = xywh2xyxy(pred)
        target = xywh2xyxy(target)

        #intersection rectangle
        x1 = torch.max(pred[:, 0], target[:, 0])
        y1 = torch.max(pred[:, 1], target[:, 1])            
        x2 = torch.min(pred[:, 2], target[:, 2])
        y2 = torch.min(pred[:, 3], target[:, 3])

        #intersection width and height
        inter_w = (x2 - x1).clamp(0)
        inter_h = (y2 - y1).clamp(0)
        inter_area = inter_w * inter_h

        #Areas
        pred_area = (pred[:, 2] - pred[:, 0]).clamp(0) * (pred[:, 3] - pred[:, 1]).clamp(0)
        target_area = (target[:, 2] - target[:, 0]).clamp(0) * (target[:, 3] - target[:, 1]).clamp(0)
        union_area = pred_area + target_area - inter_area + self.eps

        #IoU
        iou = inter_area / union_area

        #center distance & squared distance
        pred_x = (pred[:, 0] + pred[:, 2]) / 2
        pred_y = (pred[:, 1] + pred[:, 3]) / 2
        target_x = (target[:, 0] + target[:, 2]) / 2
        target_y = (target[:, 1] + target[:, 3]) / 2
        center_dist = (pred_x - target_x) ** 2 + (pred_y - target_y) ** 2 + self.eps

        #enclosing box squared
        enclose_x = torch.max(pred[:, 2], target[:, 2]) - torch.min(pred[:, 0], target[:, 0])
        enclose_y = torch.max(pred[:, 3], target[:, 3]) - torch.min(pred[:, 1], target[:, 1])
        enclose_diagonal = enclose_x ** 2 + enclose_y ** 2 + self.eps

        # center distance normalized by enclosing box diagonal
        diou = center_dist / enclose_diagonal

        #aspect ratio penalty
        pred_w, pred_h = (pred[:, 2], pred[:, 3])
        target_w, target_h = (target[:, 2], target[:, 3])
        v = (4 / (math.pi ** 2)) * (torch.atan(target_w / (target_h + self.eps)) - torch.atan(pred_w / pred_h)) ** 2

        #alpha balances aspect ratio
        with torch.no_grad():
            alpha = v / (1 - iou + v + self.eps)
        
        #base CIoU loss
        base = 1 - iou + diou + alpha * v

        #inner weighting
        weight = (iou * (1 - iou)) ** self.gamma
        loss = weight * base

        #reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss 

def decode_dfl2bbox(dist_logits, anchors, strides, bins, img_size):
    K = dist_logits.shape[0]  

    #reshape into [K, 4, bins]  
    dist = dist_logits.view(K, 4, bins)

    #probability distribution of each side
    prob = F.softmax(dist, dim=1)

    #expected value of bins 
    bin_index = torch.arange(bins, device=prob.device).float().view(1, 1, bins)
    expected_d = (prob * bin_index).sum(dim=-1)

    #convert distances from bins to pixels
    d = expected_d * strides.view(K, 1)

    #Anchor grid coords
    ax, ay = anchors[:, 0], anchors[:, 1]
    L, R, T, B = d.unbind(dim=1)

    #xywh
    x = (ax - L + ax + R) / 2
    y = (ay - T + ay + B) / 2
    w = (ax + R) - (ax - L)
    h = (ay + B) - (ay - T)
    boxes = torch.stack((x, y, w, h), dim=1)

    #Normalize to [0, 1]
    Wimg, Himg = img_size
    boxes_norm = boxes.clone()
    boxes_norm[:, 0] /= Wimg #x
    boxes_norm[:, 1] /= Himg #y
    boxes_norm[:, 2] /= Wimg #w
    boxes_norm[:, 3] /= Himg #h
    return boxes_norm

class DFLLoss(nn.Module):
    def __init__(self, bins, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        self.bins = bins

    def _soft_targets(self, d):
        #nearest lower bins index
        l = d.floor().clamp(0, self.bins - 1)
        #upper bins index
        r = (l + 1).clamp(0, self.bins - 1)
        #linear weights for left/right proximity
        wl = (r - d).clamp(0, 1)
        wr = (d - l).clamp(0, 1)
        return l.long(), r.long(), wl, wr
    
    def forward(self, logits_4c, target_discts_bins):
        K = logits_4c.shape[0]
        bins = self.bins
        sides = logits_4c.view(K, 4, bins)
        loss_side = []

        for i in range(4):
            #log-softmax over bins 
            logp = F.log_softmax(sides[:, i, :], dim=1)
            l, r, wl, wr = self._soft_targets(target_discts_bins[:, i])
            
            #log-probability for 2 nearest bins
            ll = logp[torch.arange(K), l]
            rr = logp[torch.arange(K), r]

            #soft 2-bins NLL
            loss_side.append(-(wl * ll + wr * rr))

        #average over 4 sides
        loss = sum(loss_side) / 4
        return loss.mean() if self.reduction == 'mean' else loss.sum() 

class CalsLossIWIoU_DFL(nn.Module):
    def __init__(self, head, num_class=80, box_w=1, dfl_w=1, cls_w=1):
        super().__init__()
        self.head = head
        self.iwiou_loss = InnerWIoU()
        self.dfl_loss = DFLLoss(bins=head.c)
        self.cls_loss = nn.BCEWithLogitsLoss(reduction='mean')
        self.box_w, self.dfl_w, self.cls_w = box_w, dfl_w, cls_w
    def forward(self, head_outs, targets, matches, img_size):
        device = head_outs[0].device
        loss_box_list, loss_dfl_list, loss_cls_list = [], [], []

        for lvl, x in enumerate(head_outs):
            B, C, H, W = x.shape
            box_ch, cls_ch = self.head.coords, self.head.nc

            # Split concatenated channels back into distance logits and class logits
            dist_logits = x[:, :box_ch, :, :]   # [B, 4*c, H, W]
            cls_logits  = x[:, box_ch:, :, :]   # [B, nc, H, W]

            # Flatten spatial dimensions to align with matcher indices
            dist_flat = dist_logits.permute(0, 2, 3, 1).reshape(B, H * W, -1)  # [B, HW, 4*c]
            cls_flat  = cls_logits.permute(0, 2, 3, 1).reshape(B, H * W, -1)   # [B, HW, nc]

            # Build anchors/strides for this level (reuse Head's helper)
            anchors, strides = self.head.make_anchors([x], self.head.stride[lvl:lvl+1])
            anchors = anchors.to(device)                    # [HW, 2]
            strides = strides.squeeze(1).to(device)         # [HW]

            # Gather matched predictions using matcher output
            m = matches[lvl]
            bidx, pidx, gtidx = m["bidx"], m["pidx"], m["gtidx"]

            dist_sel = dist_flat[bidx, pidx]                # [K, 4*c]
            cls_sel  = cls_flat[bidx, pidx]                 # [K, nc]
            anc_sel  = anchors[pidx]                        # [K, 2]
            str_sel  = strides[pidx]                        # [K]

            # Assemble GT boxes/labels per match
            tgt_boxes = torch.stack([targets['boxes'][bi][gi] for bi, gi in zip(bidx.tolist(), gtidx.tolist())]).to(device)  # [K, 4]
            tgt_labels = torch.tensor([targets['labels'][bi][gi] for bi, gi in zip(bidx.tolist(), gtidx.tolist())], device=device)  # [K]

            # Decode DFL logits → normalized (x,y,w,h) boxes for IWIoU
            pred_boxes = decode_dfl2bbox(dist_sel, anc_sel, str_sel, self.head.c, img_size)
            loss_box_list.append(self.iwiou(pred_boxes, tgt_boxes))

            # Build DFL soft targets: GT distances (L,R,T,B) relative to grid point, in bin units
            gt_xyxy = xywh2xyxy(tgt_boxes)
            Wimg, Himg = img_size
            gx1, gy1, gx2, gy2 = gt_xyxy[:, 0] * Wimg, gt_xyxy[:, 1] * Himg, gt_xyxy[:, 2] * Wimg, gt_xyxy[:, 3] * Himg
            ax, ay = anc_sel[:, 0], anc_sel[:, 1]
            # Distances from anchor to GT box edges
            L = (ax - gx1).clamp(min=0)
            R = (gx2 - ax).clamp(min=0)
            T = (ay - gy1).clamp(min=0)
            B = (gy2 - ay).clamp(min=0)
            # Convert pixel distances to "bin units" by dividing stride
            d_gt_bins = torch.stack([L, R, T, B], dim=1) / str_sel.view(-1, 1)  # [K, 4]
            loss_dfl_list.append(self.dfl(dist_sel, d_gt_bins))

            # Classification one-hot targets and BCEWithLogits
            target_cls = torch.zeros_like(cls_sel)
            target_cls[torch.arange(cls_sel.shape[0]), tgt_labels] = 1.0
            loss_cls_list.append(self.cls_loss(cls_sel, target_cls))

        # Aggregate losses across levels (mean reduction)
        L_box = torch.stack(loss_box_list).mean() if loss_box_list else torch.tensor(0.0, device=device)
        L_dfl = torch.stack(loss_dfl_list).mean() if loss_dfl_list else torch.tensor(0.0, device=device)
        L_cls = torch.stack(loss_cls_list).mean() if loss_cls_list else torch.tensor(0.0, device=device)

        total = self.box_w * L_box + self.dfl_w * L_dfl + self.cls_w * L_cls
        logs = {"box": L_box.item(), "dfl": L_dfl.item(), "cls": L_cls.item(), "total": total.item()}
        return total, logs

#######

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





###params###
# model_yolov8 = YOLO("yolov8l.pt")
# model_yololfd = YOLOlfd_test()
# total_params = sum(p.numel() for p in model_yolov8.parameters())
# print(f"Total parameters v8 : {total_params/1e6:.2f}M")

# total_params = sum(p.numel() for p in model_yololfd.parameters())
# print(f"Total parameters lfd : {total_params/1e6:.2f}M")
###