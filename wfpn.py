import torch
import torch.nn as nn
import torch.nn.functional as F

# Hàm GSConv đơn giản thay thế Conv2d để giảm chi phí tính toán
# class GSConv(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=4):
#         super().__init__()
#         self.group_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
#         self.pointwise_conv = nn.Conv2d(out_channels, out_channels, kernel_size=1)
#     def forward(self, x):
#         x = self.group_conv(x)
#         x = self.pointwise_conv(x)
#         return x

from yolotest import GBS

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
        self.gsconv_p3 = GBS(256, 256)
        self.gsconv_p4 = GBS(256, 256)
        self.gsconv_p5 = GBS(256, 256)

    def forward(self, input):
        C3, C4, C5 = input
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
