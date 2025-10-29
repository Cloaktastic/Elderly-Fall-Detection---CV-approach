from wfpn import WFPN
from yolotest import *
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, random_split, Dataset
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm
import os
import glob
import xml.etree.ElementTree as ET
from PIL import Image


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
model_yololfd.head = Head(n_class=2)

######################### PARAMS #########################

# total_params = sum(p.numel() for p in model_yolov8.parameters())
# print(f"Total parameters v8 : {total_params/1e6:.2f}M")

# total_params = sum(p.numel() for p in model_yololfd.parameters())
# print(f"Total parameters lfd : {total_params/1e6:.2f}M")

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

def ap_from_pr(prec, rec):
    """Trapezoidal AP computation from precision-recall curve."""
    if not prec:
        return 0.0
    rec = [0.0] + rec + [1.0]
    prec = [1.0] + prec + [0.0]
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap = sum((rec[i] - rec[i - 1]) * prec[i] for i in range(1, len(rec)))
    return ap

class VOCDataset(Dataset):
    def __init__(self, root_dir, class_map=None, transform=None):
        """
        root_dir: directory containing both images (.jpg/.png) and XML annotation files
        class_map: dict mapping class names to integer labels
                   e.g., {"person": 0, "down": 1}
        transform: optional torchvision transform for images
        """
        self.root_dir = root_dir
        self.transform = transform

        # find all xml files
        self.xml_files = glob.glob(os.path.join(root_dir, "*.xml"))
        if not self.xml_files:
            raise ValueError(f"No XML annotation files found in {root_dir}")

        # auto-build class map if not provided
        self.class_map = class_map or self._build_class_map()

    def _build_class_map(self):
        names = set()
        for xml_path in self.xml_files:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for obj in root.findall("object"):
                names.add(obj.find("name").text.strip())
        return {name: i for i, name in enumerate(sorted(names))}

    def __len__(self):
        return len(self.xml_files)

    def __getitem__(self, idx):
        xml_path = self.xml_files[idx]
        tree = ET.parse(xml_path)
        root = tree.getroot()

        img_file = root.find("filename").text
        img_path = os.path.join(self.root_dir, img_file)
        img = Image.open(img_path).convert("RGB")

        boxes = []
        labels = []
        for obj in root.findall("object"):
            name = obj.find("name").text.strip()
            label = self.class_map[name]
            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)
            w = xmax - xmin
            h = ymax - ymin
            boxes.append([xmin, ymin, w, h])
            labels.append(label)

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long)

        if self.transform:
            img = self.transform(img)

        target = {"boxes": boxes, "labels": labels}
        return img, target

def train(
    model,
    dataset,
    device,
    epochs=50,
    batch_size=8,
    lr=1e-4,
    val_split=0.1,
    num_classes=80,
    print_every=10,
    use_amp=True,
):
    """
    Generic YOLO-style training loop for a custom dataset.
    Dataset must yield:
        image: Tensor(C,H,W)
        target: {'boxes': Tensor(N,4), 'labels': Tensor(N,)}
    """

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # ----------------------------
    # Split dataset into train/val
    # ----------------------------
    n = len(dataset)
    n_val = max(1, int(n * val_split))
    n_train = n - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])
    print(f"Dataset split: {n_train} train, {n_val} val")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=lambda b: tuple(zip(*b)))
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=lambda b: tuple(zip(*b)))

    # ----------------------------
    # Optimizer + Losses
    # ----------------------------
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    wiou_loss = WIoULoss().to(device)
    bce_loss = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, running_box, running_cls = 0.0, 0.0, 0.0
        start_time = time.time()

        # ----------------------------
        # Training loop
        # ----------------------------
        for batch_i, (imgs, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)):
            imgs = torch.stack(imgs).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                preds = model(imgs)

                # decode model outputs
                if isinstance(preds, (list, tuple)):
                    boxes_list, cls_list, _ = decode_head_outputs_as_xywh(preds, model.head)
                else:
                    boxes_list, cls_list, _ = decode_head_outputs_as_xywh([preds], model.head)

                batch_loss = torch.tensor(0.0, device=device)
                batch_box_loss = torch.tensor(0.0, device=device)
                batch_cls_loss = torch.tensor(0.0, device=device)

                for bi in range(len(imgs)):
                    boxes_pred = boxes_list[bi].to(device)
                    cls_pred = cls_list[bi].to(device)
                    gt_boxes = targets[bi]["boxes"].to(device)
                    gt_labels = targets[bi]["labels"].to(device)

                    if len(gt_boxes) == 0 or len(boxes_pred) == 0:
                        continue

                    boxes_pred_xyxy = cxcywh_to_xyxy(boxes_pred)
                    gt_boxes_xyxy = cxcywh_to_xyxy(gt_boxes)

                    matched = match_gt_to_preds(boxes_pred, gt_boxes)
                    cls_targets = torch.zeros_like(cls_pred)
                    for gi, pred_idx in enumerate(matched):
                        if 0 <= pred_idx < len(boxes_pred):
                            cls_targets[pred_idx, gt_labels[gi]] = 1.0

                    cls_loss = bce_loss(cls_pred, cls_targets)
                    matched_pred, matched_gt = [], []
                    for gi, pred_idx in enumerate(matched):
                        if 0 <= pred_idx < len(boxes_pred):
                            matched_pred.append(boxes_pred_xyxy[pred_idx : pred_idx + 1])
                            matched_gt.append(gt_boxes_xyxy[gi : gi + 1])

                    if matched_pred:
                        pred_stack = torch.cat(matched_pred)
                        gt_stack = torch.cat(matched_gt)
                        box_loss = wiou_loss(pred_stack, gt_stack)
                        batch_box_loss += box_loss
                        batch_loss += box_loss + cls_loss
                    batch_cls_loss += cls_loss

            # Backprop
            scaler.scale(batch_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += batch_loss.item()
            running_box += batch_box_loss.item()
            running_cls += batch_cls_loss.item()

            if (batch_i + 1) % print_every == 0:
                avg_loss = running_loss / (batch_i + 1)
                print(f"  Batch {batch_i+1}: loss={avg_loss:.4f} box={running_box/(batch_i+1):.4f} cls={running_cls/(batch_i+1):.4f}")

        print(f"Epoch {epoch} done in {time.time()-start_time:.1f}s | avg_loss={running_loss/(batch_i+1):.4f}")

        # ----------------------------
        # Validation with torchmetrics
        # ----------------------------
        model.eval()
        metric = MeanAveragePrecision(iou_type="bbox")
        with torch.no_grad():
            for imgs, targets in tqdm(val_loader, desc="Evaluating", ncols=100):
                imgs = torch.stack(imgs).to(device)
                preds = model(imgs)
                boxes_list, cls_list, _ = decode_head_outputs_as_xywh(preds, model.head)

                preds_fmt = []
                for b, (boxes, scores) in enumerate(zip(boxes_list, cls_list)):
                    conf, labels = scores.sigmoid().max(1)
                    preds_fmt.append({
                        "boxes": cxcywh_to_xyxy(boxes).cpu(),
                        "scores": conf.cpu(),
                        "labels": labels.cpu()
                    })

                metric.update(preds_fmt, [{k: v.cpu() for k, v in t.items()} for t in targets])

            results = metric.compute()
            print(f"Validation — mAP@0.5: {results['map_50']:.4f}, mAP@0.5:0.95: {results['map']:.4f}, Precision: {results['map_per_class'].mean() if results['map_per_class'] is not None else 0:.4f}")

    print("✅ Training complete!")
    return model

dataset = VOCDataset(
    root_dir="E:\VScode\Elderly-Fall-Detection---CV-approach\\test_data",
    transform=transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor()
    ])
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = model_yololfd

train(model, dataset, device, epochs=50, batch_size=1)

