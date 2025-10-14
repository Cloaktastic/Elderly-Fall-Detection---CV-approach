from wfpn import WFPN
from yolotest import *
import matplotlib as plt
import time

class YOLOlfd_test(nn.Module):
    def __init__(self, use_ema = False, ema_decay = 0.9999, device= None):
        super().__init__()
        self.backbone = Backbone()
        self.neck = WFPN([256, 512, 1024])
        self.head = Head()

        ## EMA ##
        self.use_ema = use_ema
        self.ema = EMA(self, decay=ema_decay, device=device) if use_ema else None
    
    def forward(self, inputs):
        x = self.backbone(inputs)
        x = self.neck(x)
        x = self.head(x)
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

######################### PARAMS #########################

total_params = sum(p.numel() for p in model_yolov8.parameters())
print(f"Total parameters v8 : {total_params/1e6:.2f}M")

total_params = sum(p.numel() for p in model_yololfd.parameters())
print(f"Total parameters lfd : {total_params/1e6:.2f}M")




from torchvision.datasets import CocoDetection
from torchvision import transforms

def get_coco128(root="./data/coco128"):
    """Minimal COCO128 loader (only for demo)."""
    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor()
    ])
    dataset = CocoDetection(
        root=f"{root}/images/train2017",
        annFile=f"{root}/annotations/instances_train2017.json",
        transform=transform
    )
    return dataset


# ==============================
#   TRAINING LOOP
# ==============================
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics import YOLO
from tqdm import tqdm
import time


def train(model, dataset, device, epochs=3, batch_size=2, lr=1e-4, save_path="weights/YOLOlfd_wiou.pt"):
    model.train()
    model.to(device)

    dl = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                    collate_fn=lambda x: tuple(zip(*x)))  # returns (images_list, targets_list)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    wiou = WIoULoss()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    for epoch in range(epochs):
        epoch_loss = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch+1}/{epochs}")
        for imgs_list, targets_list in pbar:
            # imgs_list: tuple of image tensors (C,H,W) from CocoDetection transform
            # Stack to (B,C,H,W)
            imgs = torch.stack(imgs_list).to(device)

            optimizer.zero_grad()

            # forward through backbone -> neck -> head (training-mode head returns list per scale)
            feats = model.backbone(imgs)              # returns tuple (C3,C4,C5)
            neck_outs = model.neck(feats)             # returns 3 feature maps
            head_outs = model.head(neck_outs)         # returns list of 3 tensors (B, no, H, W)

            # decode head outputs into per-image predicted boxes (cx,cy,w,h) and cls scores
            boxes_per_image, cls_per_image, strides = decode_head_outputs_as_xywh(head_outs, model.head)
            # boxes_per_image[i] is (Npred,4), cls_per_image[i] is (Npred, nc)

            batch_loss = 0.0
            for i in range(len(imgs_list)):
                img_tensor = imgs_list[i]
                _, H, W = img_tensor.shape
                device_img = imgs.device

                # prepare GT boxes for image i
                targets = targets_list[i]  # list of coco annotations (dicts) for image i
                if len(targets) == 0:
                    continue

                gt_boxes = []
                for t in targets:
                    # COCO returns bbox as [x, y, w, h] (top-left)
                    bbox = t['bbox']
                    # convert to cx,cy,w,h in pixels
                    cxcywh = coco_bbox_to_cxcywh(bbox, W, H)
                    gt_boxes.append(cxcywh)
                gt_boxes = torch.stack(gt_boxes, dim=0).to(device_img)  # (Ng,4)

                # get predicted boxes for this image
                preds = boxes_per_image[i].to(device_img)  # (Npred,4) cx,cy,w,h

                # match each gt to nearest predicted box
                matched_idx = match_gt_to_preds(preds, gt_boxes)
                if matched_idx.numel() == 0:
                    continue

                matched_preds = preds[matched_idx]  # (Ng,4)

                # convert to xyxy for WIoU
                pred_xyxy = cxcywh_to_xyxy(matched_preds)
                gt_xyxy = cxcywh_to_xyxy(gt_boxes)

                # compute WIoU loss between matched pairs
                loss = wiou(pred_xyxy, gt_xyxy)
                batch_loss += loss

            if batch_loss == 0:
                # no GT in batch (rare), skip backward
                continue

            # average over images that had GT
            batch_loss = batch_loss / len(imgs_list)
            batch_loss.backward()
            optimizer.step()

            step_loss = batch_loss.item()
            epoch_loss += step_loss
            pbar.set_postfix(loss=f"{step_loss:.4f}")

        mean_loss = epoch_loss / len(dl)
        print(f"Epoch {epoch+1} mean loss: {mean_loss:.6f}")
        # save intermediate checkpoint
        torch.save(model.state_dict(), save_path)

    print("Training finished. Final weights saved to:", save_path)
    return model

# ---------------------------
# 6) Example usage (if run as script)
# ---------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Instantiate your custom model (from your main.py pattern)
    class YOLOlfd_edge(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone()
            self.neck = WFPN([256, 512, 1024])
            self.head = Head()

    model = YOLOlfd_edge()

    # Minimal COCO128 loader (assumes you've downloaded coco128 into ./data/coco128)
    transform = transforms.Compose([transforms.Resize((640, 640)), transforms.ToTensor()])
    coco_root = "./data/coco128"
    dataset = CocoDetection(os.path.join(coco_root, "images/train2017"),
                            os.path.join(coco_root, "annotations/instances_train2017.json"),
                            transform=transform)

    # Train (3 epochs as quick test)
    trained_model = train(model, dataset, device, epochs=3, batch_size=2, lr=1e-4)