import math, os, random, cv2, numpy as np, torch, copy
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import xml.etree.ElementTree as ET
import torch.optim as optim
from types import SimpleNamespace
import matplotlib.pyplot as plt
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_convert, nms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics.utils.loss import v8DetectionLoss as DetectionLoss
from tqdm import tqdm
### BACKBONE ###

class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, (k - 1) // 2, bias=False)
        self.batchnorm = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True) if act is True else nn.Identity()
    def forward(self, x):
        return self.act(self.batchnorm(self.conv(x)))

class RGModule(nn.Module):
    def __init__(
        self,
        inp,
        oup,
        kernel_size=1,
        dw_size=3,
        stride=1,
        silu=True,
        deploy=False,
        reparam_bn=True,
        reparam_identity=False
    ):
        super(RGModule, self).__init__()
        init_channels = oup
        new_channels = oup
        self.deploy = deploy
        self.stride = stride

        # Primary conv (1x1)
        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.SiLU(inplace=True) if silu else nn.Identity()
        )

        # Reparam fusion branches (Identity + BN or Identity + Identity)
        fusion_conv = []
        fusion_bn = []
        if not deploy and reparam_bn:
            fusion_conv.append(nn.Identity())
            fusion_bn.append(nn.BatchNorm2d(init_channels))
        if not deploy and reparam_identity:
            fusion_conv.append(nn.Identity())
            fusion_bn.append(nn.Identity())

        # Use ModuleList (iterable) — easier to iterate over and swap later
        self.fusion_conv = nn.ModuleList(fusion_conv)
        self.fusion_bn = nn.ModuleList(fusion_bn)

        # Cheap operation (depthwise conv)
        # Note: groups = init_channels (depthwise)
        if not deploy:
            self.cheap_operation = nn.Sequential(
                nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2,
                          groups=init_channels, bias=False),
                nn.BatchNorm2d(new_channels)
            )
        else:
            # deployed form: just the conv (with bias)
            self.cheap_operation = nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2,
                                             groups=init_channels, bias=True)

        # Activation
        self.silu = nn.SiLU(inplace=True) if silu else nn.Identity()

    def forward(self, x):
        x1 = self.primary_conv(x)          # primary features
        x2 = self.cheap_operation(x1)      # cheap (depthwise) features
        # add fusion branches (Identity -> BN or Identity -> Identity)
        for conv, bn in zip(self.fusion_conv, self.fusion_bn):
            x2 = x2 + bn(conv(x1))
        return self.silu(x2)

    # ---------- fusion helpers ----------
    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1: torch.Tensor) -> torch.Tensor:
        """Pad (C_out, C_in, 1, 1) -> (C_out, C_in, 3, 3)."""
        return F.pad(kernel1x1, [1, 1, 1, 1])

    @staticmethod
    def _fuse_bn_tensor(conv, bn):
        """
        Fuse (conv or Identity) with bn (BatchNorm2d or Identity) into (kernel, bias).
        Returns:
            kernel: Tensor shaped (out_ch, in_ch_per_group, kH, kW)
            bias:   Tensor shaped (out_ch,)
        """
        # Determine kernel (conv weight or identity 1x1)
        if isinstance(conv, nn.Conv2d):
            kernel = conv.weight.detach().clone()   # shape (out_ch, in_ch_per_group, k, k)
            device = kernel.device
            out_ch = kernel.shape[0]
        else:
            # conv is Identity -> must use bn to determine out channels & device
            assert isinstance(conv, nn.Identity)
            assert isinstance(bn, (nn.BatchNorm2d, nn.Identity)), "bn must be BatchNorm2d or Identity"
            if isinstance(bn, nn.BatchNorm2d):
                out_ch = bn.running_mean.shape[0]
                device = bn.weight.device
            else:
                out_ch = 1  # fallback
                device = next(bn.parameters(), torch.tensor(0)).device
                kernel = torch.eye(out_ch, dtype=torch.float32, device=device)[:, None, None, None]

            # create (out_ch, 1, 1, 1) identity kernel
            kernel = torch.zeros((out_ch, 1, 1, 1), dtype=torch.float32, device=device)
            for i in range(out_ch):
                kernel[i, 0, 0, 0] = 1.0

        # Fuse with BN (if BN present)
        if isinstance(bn, nn.BatchNorm2d):
            rm = bn.running_mean.to(device)
            rv = bn.running_var.to(device)
            gamma = bn.weight.to(device)
            beta = bn.bias.to(device)
            eps = bn.eps
            std = torch.sqrt(rv + eps)
            # scale shape must broadcast properly
            scale = (gamma / std).reshape(-1, 1, 1, 1)
            fused_kernel = kernel * scale
            fused_bias = beta - (gamma * rm) / std
            return fused_kernel, fused_bias
        else:
            # bn is Identity -> no scaling, zero bias
            fused_bias = torch.zeros(kernel.shape[0], device=kernel.device)
            return kernel, fused_bias

    def get_equivalent_kernel_bias(self):
        """
        Compute the equivalent depthwise 3x3 kernel and bias that replicate:
          out = cheap_operation(x1) + sum( bn_i(conv_i(x1)) )
        Returns: kernel3x3 (Tensor), bias3x3 (Tensor)
        """
        # cheap_operation should be Sequential([Conv2d, BN]) in training mode
        # If it's already deployed (Conv2d with bias), handle separately
        if isinstance(self.cheap_operation, nn.Conv2d):
            # already deployed conv: return its weight & bias
            k = self.cheap_operation.weight.detach().clone()
            b = self.cheap_operation.bias.detach().clone() if (self.cheap_operation.bias is not None) else torch.zeros(k.shape[0], device=k.device)
            return k, b

        # cheap_operation[0] is Conv2d, cheap_operation[1] is BN
        conv_dw = self.cheap_operation[0]
        bn_dw = self.cheap_operation[1]
        kernel3x3, bias3x3 = self._fuse_bn_tensor(conv_dw, bn_dw)  # yields shape (out_ch, 1, 3, 3) for depthwise

        # Add contributions from fusion branches (each conv is Identity fused with its BN)
        for conv, bn in zip(self.fusion_conv, self.fusion_bn):
            k1x1, b1x1 = self._fuse_bn_tensor(conv, bn)  # returns (out_ch, 1, 1,1) or (out_ch,1,1,1)
            k3x3_from_1x1 = self._pad_1x1_to_3x3_tensor(k1x1)
            kernel3x3 = kernel3x3 + k3x3_from_1x1
            bias3x3 = bias3x3 + b1x1
        return kernel3x3, bias3x3

    def switch_to_deploy(self):
        """
        Replace training-time cheap_operation + fusion branches with a single fused depthwise Conv2d (bias=True).
        """
        # If already deployed, nothing to do
        if self.deploy:
            return

        # compute fused kernel & bias
        kernel3x3, bias3x3 = self.get_equivalent_kernel_bias()
        # kernel3x3 shape: (out_ch, in_ch_per_group, 3,3). For depthwise in_ch_per_group == 1 typically.
        out_ch = kernel3x3.shape[0]

        # Build depthwise conv: in_channels must equal out_ch when groups=out_ch
        fused_conv = nn.Conv2d(in_channels=out_ch, out_channels=out_ch,
                               kernel_size=3, stride=1, padding=1, groups=out_ch, bias=True)
        # copy weights & bias (shapes match: (out_ch,1,3,3))
        fused_conv.weight.data.copy_(kernel3x3)
        fused_conv.bias.data.copy_(bias3x3)

        # Replace cheap_operation with fused conv and remove fusion branches
        self.cheap_operation = fused_conv
        # delete fusion lists
        self.fusion_conv = nn.ModuleList()
        self.fusion_bn = nn.ModuleList()
        self.deploy = True

class SqueezeExcite(nn.Module):
    """
    Lightweight Squeeze-and-Excitation block compatible with RGModule.

    Args:
        in_channels (int): Number of input channels.
        se_ratio (float): Reduction ratio (e.g., 0.25 for 1/4 compression).
        act_layer (nn.Module): Activation after first FC layer (default: SiLU).
    """
    def __init__(self, in_channels, se_ratio=0.25, act_layer=nn.SiLU):
        super(SqueezeExcite, self).__init__()
        reduced_channels = max(1, int(in_channels * se_ratio))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Conv2d(in_channels, reduced_channels, 1, bias=True)
        self.act1 = act_layer(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, 1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        # Global context
        s = self.avg_pool(x)
        s = self.fc1(s)
        s = self.act1(s)
        s = self.fc2(s)
        s = self.gate(s)
        return x * s


class RepGhostBottleneck(nn.Module):
    """RepGhost bottleneck w/ optional SE"""

    def __init__(
        self,
        in_chs,
        out_chs,
        dw_kernel_size=3,
        stride=1,
        se_ratio=0.0,
        shortcut=True,
        reparam=True,
        reparam_bn=True,
        reparam_identity=False,
        deploy=False,
    ):
        super(RepGhostBottleneck, self).__init__()
        has_se = se_ratio is not None and se_ratio > 0.0
        self.stride = stride
        self.enable_shortcut = shortcut
        self.in_chs = in_chs
        self.out_chs = out_chs
        mid_chs = int(out_chs * 2)

        self.split_chs = int(in_chs * 0.5)

        # Point-wise expansion
        self.ghost1 = RGModule(
            self.split_chs,
            mid_chs,
            silu=True,
            reparam_bn=reparam and reparam_bn,
            reparam_identity=reparam and reparam_identity,
            deploy=deploy,
        )

        # Depth-wise convolution
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(
                mid_chs,
                mid_chs,
                dw_kernel_size,
                stride=stride,
                padding=(dw_kernel_size - 1) // 2,
                groups=mid_chs,
                bias=False,
            )
            self.bn_dw = nn.BatchNorm2d(mid_chs)

        # Squeeze-and-excitation
        if has_se:
            self.se = SqueezeExcite(mid_chs, se_ratio=se_ratio)
        else:
            self.se = None

        # Point-wise linear projection
        self.ghost2 = RGModule(
            mid_chs + (in_chs - self.split_chs),
            out_chs,
            silu=False,
            reparam_bn=reparam and reparam_bn,
            reparam_identity=reparam and reparam_identity,
            deploy=deploy,
        )

        # shortcut
        if self.enable_shortcut:
            if in_chs == out_chs and self.stride == 1:
                self.shortcut_layer = nn.Identity()
            else:
                self.shortcut_layer = nn.Sequential(
                    nn.Conv2d(
                        in_chs,
                        in_chs,
                        dw_kernel_size,
                        stride=stride,
                        padding=(dw_kernel_size - 1) // 2,
                        groups=in_chs,
                        bias=False,
                    ),
                    nn.BatchNorm2d(in_chs),
                    nn.Conv2d(
                        in_chs, out_chs, 1, stride=1,
                        padding=0, bias=False,
                    ),
                    nn.BatchNorm2d(out_chs),
                )
        else:
            self.shortcut_layer = None


    def forward(self, x):
        residual = x
        c = x.shape[1] // 2
        x1, x2 = x[:, :c, :, :], x[:, c:, :, :]

        # 1st repghost bottleneck
        x1 = self.ghost1(x1)

        # Depth-wise convolution
        if self.stride > 1:
            x1 = self.conv_dw(x1)
            x1 = self.bn_dw(x1)

            x2 = F.avg_pool2d(x2, kernel_size=2, stride=2)


        # Squeeze-and-excitation
        if self.se is not None:
            x1 = self.se(x1)

        x = torch.cat([x1, x2], dim=1)

        # 2nd repghost bottleneck
        x = self.ghost2(x)

        if self.enable_shortcut:
            # Apply shortcut to the original residual
            residual = self.shortcut_layer(residual)
            return x + residual
        else:
            return x

class CSRG(nn.Module):
    def __init__(self, in_ch, out_ch, num_blocks = 1, dw_kernel = 3, stride = 1, se_ratio= 0.0, shortcut= True, reparam =True, reparam_bn = True, reparam_identity = True, deploy = False):
        super().__init__()
        self.left_ch = (in_ch + 1) // 2  # even-indexed
        self.right_ch = in_ch // 2
        self.stride = stride
        # top (even) path: CBS + SRG (RepGhost bottleneck)
        self.top_cbs = Conv(self.left_ch, self.left_ch, k=1, s=1)

        blocks = []
        for i in range(num_blocks):
            blocks.append(RepGhostBottleneck(in_chs = self.left_ch,
                                             out_chs = self.left_ch,
                                             dw_kernel_size = dw_kernel,
                                             stride = stride if i == 0 else 1,
                                             se_ratio = se_ratio,
                                             shortcut = False,
                                             reparam = reparam,
                                             reparam_bn = reparam_bn,
                                             reparam_identity = reparam_identity,
                                             deploy = deploy
            ))

        self.top_srg = nn.Sequential(*blocks)

        # bottom (odd) path: lightweight CBS
        self.bot_cbs = Conv(self.right_ch, self.right_ch, k=1, s=1)

        # merge path
        self.post_cbs = Conv(self.left_ch + self.right_ch, out_ch, k=1, s=1)

    def forward(self, x):
        # cross-split channels (even indices -> top, odd indices -> bottom)
        x_even = x[:, 0::2, :, :]
        x_odd = x[:, 1::2, :, :]

        # process each path
        top = self.top_cbs(x_even)
        top = self.top_srg(top)
        bottom = self.bot_cbs(x_odd)

        if self.stride > 1:
            bottom = F.avg_pool2d(bottom, kernel_size=2, stride=2)

        # concat and fuse
        out = torch.cat([top, bottom], dim=1)
        out = self.post_cbs(out)
        return out



class SPPF(nn.Module):
    def __init__(self, c_in, c_out, k=5):
        super().__init__()
        cm = c_in // 2

        self.cv1 = Conv(c_in, cm, k=1, s=1)
        self.cv2 = Conv(cm * 4, c_out, k=1, s=1)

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

        self.stem = Conv(c_in, 64, k=3, s=2)

        self.conv_1 = Conv(64, 128, k=3, s=2)
        self.CSRG_1 = CSRG(128, 128, num_blocks=2, shortcut=shortcut)

        self.conv_2 = Conv(128, 256, k=3, s=2)
        self.CSRG_2 = CSRG(256, 256, num_blocks=4, shortcut=shortcut)

        self.conv_3 = Conv(256, 512, k=3, s=2)
        self.CSRG_3 = CSRG(512, 512, num_blocks=6, shortcut=shortcut)

        self.conv_4 = Conv(512, 1024, k=3, s=2)
        self.CSRG_4 = CSRG(1024, 1024, num_blocks=2, shortcut=shortcut)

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



class DFLHead(nn.Module):
    """
    Decoupled DFL Head for YOLOv8-style models.
    This head takes 3 feature maps from the neck (P3, P4, P5) and
    produces regression (box) and classification (cls) predictions.
    """
    def __init__(self, num_classes, reg_max=16, in_channels_list=(256, 256, 256), mid_channels=256):
        super().__init__()
        self.nc = num_classes
        self.reg_max = reg_max  # DFL regression dimension
        self.no = (self.reg_max * 4) + self.nc
        self.in_channels_list = in_channels_list
        self.num_levels = len(in_channels_list) # Should be 3 (P3, P4, P5)


        # Strides for P3, P4, P5 levels
        self.stride = torch.tensor([8., 16., 32.])

        # DFL projection tensor (0, 1, 2, ..., reg_max-1)
        self.register_buffer('proj', torch.arange(self.reg_max).float())

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()

        # Build the prediction layers for each FPN level
        for ch_in in self.in_channels_list:
            # Classification branch
            self.cls_convs.append(
                nn.Sequential(
                    Conv(ch_in, mid_channels, k=3, s=1),
                    Conv(mid_channels, mid_channels, k=3, s=1)
                )
            )
            self.cls_preds.append(
                nn.Conv2d(mid_channels, self.nc, 1)
            )

            # Regression branch
            self.reg_convs.append(
                nn.Sequential(
                    Conv(ch_in, mid_channels, k=3, s=1),
                    Conv(mid_channels, mid_channels, k=3, s=1)
                )
            )
            self.reg_preds.append(
                nn.Conv2d(mid_channels, 4 * self.reg_max, 1) # 4 sides * reg_max
            )

    def forward(self, feats):
        """
        Forward pass.
        - In training: returns a list of raw (reg, cls) logits for each level.
        - In inference: returns a concatenated tensor of decoded boxes and scores.
        """
        raw_preds = []
        anchor_grids = []
        stride_tensor_list = []
        batch_size = feats[0].shape[0]

        # Process each feature level
        for i in range(self.num_levels):
            x = feats[i]
            stride = self.stride[i]
            h, w = x.shape[2:]

            # Get raw predictions
            x_cls_feat = self.cls_convs[i](x)
            x_cls_pred = self.cls_preds[i](x_cls_feat) # (B, C, H, W)

            x_reg_feat = self.reg_convs[i](x)
            x_reg_pred = self.reg_preds[i](x_reg_feat) # (B, 4*reg_max, H, W)

            x_pred_cat = torch.cat((x_reg_pred, x_cls_pred), dim=1)
            raw_preds.append(x_pred_cat)

            # For inference, we need to generate anchor grids
            if not self.training:
                # Create anchor grid (centers)
                grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
                # shape (1, HW, 2)
                grid = torch.stack((grid_x, grid_y), 2).view(1, -1, 2)
                anchor_grids.append(grid.to(x.device, x.dtype))

                # Create stride tensor
                # shape (1, HW, 1)
                stride_tensor_list.append(
                    torch.full((1, h * w, 1), stride, device=x.device, dtype=x.dtype)
                )

        # --- Training Output ---
        # Return raw logits for v8DetectionLoss
        if self.training:
            return raw_preds

        # --- Inference Output ---
        # Decode and concatenate predictions from all levels

        # Concatenate all levels
        reg_preds_list = []
        cls_preds_list = []

        # raw_preds is now a list of [cat_tensor1, cat_tensor2, ...]
        for cat_tensor in raw_preds:
            # cat_tensor shape: (B, 4*reg_max + nc, H, W)

            # 1. Split the concatenated tensor back into reg and cls
            reg_pred, cls_pred = torch.split(cat_tensor, [self.reg_max * 4, self.nc], dim=1)

            # 2. Reshape and append to lists
            reg_preds_list.append(reg_pred.view(batch_size, self.reg_max * 4, -1))
            cls_preds_list.append(cls_pred.view(batch_size, self.nc, -1))

        # 3. Concatenate all levels just like before, but from the new lists
        reg_preds_cat = torch.cat(reg_preds_list, dim=-1).permute(0, 2, 1)
        cls_preds_cat = torch.cat(cls_preds_list, dim=-1).permute(0, 2, 1)

        # (1, N_anchors, 2) -> (B, N_anchors, 2)
        anchor_grids_cat = torch.cat(anchor_grids, dim=1).repeat(batch_size, 1, 1)
        # (1, N_anchors, 1) -> (B, N_anchors, 1)
        stride_tensor_cat = torch.cat(stride_tensor_list, dim=1).repeat(batch_size, 1, 1)

        # Decode DFL (Distribution Focal Loss)
        # (B, N_anchors, 4*reg_max) -> (B, N_anchors, 4, reg_max)
        reg_dist = reg_preds_cat.view(batch_size, -1, 4, self.reg_max)
        # Apply softmax and matrix multiplication with (0, 1, ..., reg_max-1)
        # (B, N_anchors, 4, reg_max) @ (reg_max) -> (B, N_anchors, 4)
        decoded_ltrb_offsets = F.softmax(reg_dist, dim=-1) @ self.proj.to(reg_dist.device)

        # Convert anchor centers + offsets to [x1, y1, x2, y2]
        anchor_cx = anchor_grids_cat[..., 0] # (B, N_anchors)
        anchor_cy = anchor_grids_cat[..., 1] # (B, N_anchors)

        # ltrb offsets
        offset_l, offset_t, offset_r, offset_b = decoded_ltrb_offsets.chunk(4, dim=-1) # (B, N_anchors, 1)

        # (B, N_anchors)
        x1 = (anchor_cx - offset_l.squeeze(-1)) * stride_tensor_cat.squeeze(-1)
        y1 = (anchor_cy - offset_t.squeeze(-1)) * stride_tensor_cat.squeeze(-1)
        x2 = (anchor_cx + offset_r.squeeze(-1)) * stride_tensor_cat.squeeze(-1)
        y2 = (anchor_cy + offset_b.squeeze(-1)) * stride_tensor_cat.squeeze(-1)

        # Decoded boxes: (B, N_anchors, 4)
        decoded_boxes = torch.stack([x1, y1, x2, y2], dim=-1)

        # Decoded scores: (B, N_anchors, num_classes)
        decoded_scores = cls_preds_cat.sigmoid()

        # Output shape: (B, N_anchors, 4 + num_classes)
        return torch.cat([decoded_boxes, decoded_scores], dim=-1)
    


    # Hàm GSConv đơn giản thay thế Conv2d để giảm chi phí tính toán
class GSConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=4):
        super().__init__()
        self.group_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.pointwise_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1)
    def forward(self, x):
        x = self.group_conv(x)
        x = self.pointwise_conv(x)
        return x

# Module hợp nhất đặc trưng có trọng số học được
class WeightedFusion(nn.Module):
    def __init__(self, num_inputs):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_inputs))  # Khởi tạo trọng số đều
    def forward(self, features):
        w = F.softmax(self.weights, dim=0)  # Chuẩn hóa trọng số thành xác suất
        fused = 0
        for i, f in enumerate(features):
            fused += w[i] * f
        return fused

# WFPN - mạng kết hợp đặc trưng đa tầng với các kết nối chéo và weighted fusion
class WFPN(nn.Module):
    def __init__(self, channels_list):
        super().__init__()
        # Chuẩn hóa số kênh đầu vào về 256 để dễ kết hợp
        self.conv_c3 = nn.Conv2d(channels_list[0], 256, 1)
        self.conv_c4 = nn.Conv2d(channels_list[1], 256, 1)
        self.conv_c5 = nn.Conv2d(channels_list[2], 256, 1)

        # Các module weighted fusion tương ứng với từng tầng đặc trưng
        self.wfuse_p3 = WeightedFusion(3)  # Kết hợp 3 nguồn đặc trưng cho P3
        self.wfuse_p4 = WeightedFusion(3)  # Kết hợp 3 nguồn cho P4
        self.wfuse_p5 = WeightedFusion(3)  # Kết hợp 3 nguồn cho P5

        # GSConv giúp xử lý đặc trưng sau fusion, giảm tính toán
        self.gsconv_p3 = GSConv(256, 256)
        self.gsconv_p4 = GSConv(256, 256)
        self.gsconv_p5 = GSConv(256, 256)

    def forward(self, C3, C4, C5):
        # Chuẩn hóa kênh
        c3 = self.conv_c3(C3)  # Ví dụ kích thước 80x80
        c4 = self.conv_c4(C4)  # 40x40
        c5 = self.conv_c5(C5)  # 20x20

        # Upsample và downsample để đồng bộ kích thước đặc trưng khi kết hợp
        c5_upsample_to_c4 = F.interpolate(c5, size=c4.shape[-2:], mode='nearest')
        c5_upsample_to_c3 = F.interpolate(c5, size=c3.shape[-2:], mode='nearest')
        c4_upsample_to_c3 = F.interpolate(c4, size=c3.shape[-2:], mode='nearest')

        c3_down_to_c4 = F.max_pool2d(c3, kernel_size=2, stride=2)
        c3_down_to_c5 = F.max_pool2d(c3_down_to_c4, kernel_size=2, stride=2)
        c4_down_to_c5 = F.max_pool2d(c4, kernel_size=2, stride=2)

        # Weighted fusion theo cấu trúc WFPN
        p3_fused = self.wfuse_p3([c3, c4_upsample_to_c3, c5_upsample_to_c3])
        p4_fused = self.wfuse_p4([c4, c5_upsample_to_c4, c3_down_to_c4])
        p5_fused = self.wfuse_p5([c5, c4_down_to_c5, c3_down_to_c5])

        # Xử lý đặc trưng fusion bằng GSConv
        p3_out = self.gsconv_p3(p3_fused)
        p4_out = self.gsconv_p4(p4_fused)
        p5_out = self.gsconv_p5(p5_fused)

        return p3_out, p4_out, p5_out


class YOLOModel(nn.Module):
    def __init__(self, num_classes, reg_max=16, cfg=None):
        super().__init__()
        self.args = cfg
        self.backbone = Backbone()
        self.neck = WFPN(channels_list=[256, 512, 1024])
        self.head = DFLHead(num_classes=num_classes, reg_max=reg_max,
                            in_channels_list=(256, 256, 256))

        self.model = nn.ModuleList([self.head])
        self.stride = self.head.stride
        self.reg_max = self.head.reg_max

    def forward(self, x):
        f_bb = self.backbone(x)
        f_neck = self.neck(*f_bb)
        outputs = self.head(f_neck)

        return outputs
    

# VOC Dataset Class extract from XML annotations
class VOCDataset(Dataset):
    def __init__(self, data_dir, class_names, img_size=640, transforms=None):
        self.data_dir = data_dir
        self.class_names = class_names
        self.img_size = img_size
        self.transforms = transforms
        self.img_files = [
            f for f in os.listdir(data_dir)
            if f.lower().endswith(('.jpg', '.png'))
        ]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_name = self.img_files[idx]
        img_path = os.path.join(self.data_dir, img_name)
        ann_path = os.path.join(self.data_dir, os.path.splitext(img_name)[0] + ".xml")

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Albumentations expects RGB
        h0, w0 = img.shape[:2]

        boxes, cls = [], []
        if os.path.exists(ann_path):
            tree = ET.parse(ann_path)
            root = tree.getroot()
            for obj in root.findall("object"):
                name = obj.find("name").text.strip()
                if name not in self.class_names:
                    continue
                label = self.class_names.index(name)
                bndbox = obj.find("bndbox")
                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)
                # Clamp boxes to image dimensions
                xmin = max(0, min(xmin, w0))
                ymin = max(0, min(ymin, h0))
                xmax = max(0, min(xmax, w0))
                ymax = max(0, min(ymax, h0))
                if xmax > xmin and ymax > ymin:
                     boxes.append([xmin, ymin, xmax, ymax])
                     cls.append(label)
        else:
            print(f"Warning: Annotation file not found: {ann_path}")

        # Apply transforms
        transformed = self.transforms(image=img, bboxes=boxes, class_labels=cls)
        img_tensor = transformed['image']

        # Data for Validation (unnormalized xyxy)
        target_boxes_xyxy = torch.tensor(transformed['bboxes'], dtype=torch.float32)
        target_labels = torch.tensor(transformed['class_labels'], dtype=torch.int64)

        # Data for Training (normalized xywh)
        h, w = self.img_size, self.img_size
        train_boxes_xywhn = torch.empty_like(target_boxes_xyxy)
        if len(target_boxes_xyxy) > 0:
            # Convert xyxy (unnorm) to xywh (unnorm)
            train_boxes_xywh = box_convert(target_boxes_xyxy, in_fmt='xyxy', out_fmt='xywh')
            # Normalize xywh
            train_boxes_xywhn[:, 0] = train_boxes_xywh[:, 0] / w
            train_boxes_xywhn[:, 1] = train_boxes_xywh[:, 1] / h
            train_boxes_xywhn[:, 2] = train_boxes_xywh[:, 2] / w
            train_boxes_xywhn[:, 3] = train_boxes_xywh[:, 3] / h

        train_cls = target_labels.unsqueeze(-1)

        return {
            "img": img_tensor,
            # For Training Loss
            "train_cls": train_cls,
            "train_bboxes_xywhn": train_boxes_xywhn,
            # For Validation Metric
            "target_xyxy": target_boxes_xyxy,
            "target_labels": target_labels,
        }

def train_collate_fn(batch):
    """Collates data for training."""
    imgs = torch.stack([b["img"] for b in batch])
    cls_list = [b["train_cls"] for b in batch]
    bboxes_list = [b["train_bboxes_xywhn"] for b in batch]

    batch_idx_list = []
    cls_cat_list = []
    bboxes_cat_list = []

    for i, (c, b) in enumerate(zip(cls_list, bboxes_list)):
        n = len(c)
        if n > 0:
            batch_idx_list.append(torch.full((n,), i, dtype=torch.int64))
            cls_cat_list.append(c)
            bboxes_cat_list.append(b)

    batch_idx = torch.cat(batch_idx_list, 0) if len(batch_idx_list) > 0 else torch.empty((0,), dtype=torch.int64)
    cls = torch.cat(cls_cat_list, 0) if len(cls_cat_list) > 0 else torch.empty((0, 1), dtype=torch.int64)
    bboxes = torch.cat(bboxes_cat_list, 0) if len(bboxes_cat_list) > 0 else torch.empty((0, 4), dtype=torch.float32)

    return {"img": imgs, "cls": cls, "bboxes": bboxes, "batch_idx": batch_idx}

def val_collate_fn(batch):
    """Collates data for validation."""
    imgs = torch.stack([b["img"] for b in batch])
    targets = []
    for b in batch:
        targets.append({
            "boxes": b["target_xyxy"],
            "labels": b["target_labels"],
        })
    return {"img": imgs, "targets": targets}