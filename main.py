from wfpn import WFPN, GSConv
from yolotest import *

class YOLOlfd_test(nn.Module):
    def __init__(self, use_ema = False, ema_decay = 0.9999, device= None):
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


model_yolov8 = YOLO("yolov8l.pt")
model_yololfd = YOLOlfd_test()
total_params = sum(p.numel() for p in model_yolov8.parameters())
print(f"Total parameters v8 : {total_params/1e6:.2f}M")

total_params = sum(p.numel() for p in model_yololfd.parameters())
print(f"Total parameters lfd : {total_params/1e6:.2f}M")
#

