from matplotlib import transforms
from ultralytics import YOLO
import config

import torch
from model import SSDModel
from backbone import ResNet50Backbone
from anchors import build_all_anchors
from torchvision.ops import nms
import numpy as np
import cv2

# This is for loading models from YOLO
class WeaponDetector:
    def __init__(self):
        self.model = YOLO(config.MODEL_PATH)

    def detect(self, frame):
        results = self.model(frame, conf=config.CONFIDENCE_THRESHOLD, verbose=False)

        detected = False
        weapon_type = None
        confidence = 0.0
        annotated_frame = frame

        for r in results:
            annotated_frame = r.plot()

            if r.boxes is None:
                continue

            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])

                # 🔥 FILTER ONLY WEAPONS
                if cls_name.lower() in config.WEAPON_CLASSES:
                    detected = True
                    weapon_type = cls_name
                    confidence = conf
                    break

        return annotated_frame, detected, weapon_type, confidence


# This is for loading models from SSD
class SSDWeaponDetector:
    def __init__(self):
        # 1. Setup Architecture exactly as in updated_train.py
        backbone = ResNet50Backbone()
        self.model = SSDModel(
            backbone=backbone, 
            feature_channels=[512, 1024, 2048], 
            num_anchors=config.ANCHORS_PER_CELL,
            num_classes=config.NUM_CLASSES      
        )

        # 2. Load the Checkpoint
        checkpoint = torch.load(config.MODEL_PATH, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        # 3. Load Anchors for Decoding
        # These must be the same anchors used in DetectionDataset
        self.anchors = build_all_anchors() 
        self.names = ["background"] + config.WEAPON_CLASSES

    def decode_boxes(self, bbox_preds, anchors):
        """
        Converts SSD offsets into predicted [x1, y1, x2, y2] coordinates.
        Matches the logic expected by your ssd_loss.
        """
        # Standard SSD decoding: anchor_center + (offset * anchor_size)
        a_width = anchors[:, 2] - anchors[:, 0]
        a_height = anchors[:, 3] - anchors[:, 1]
        a_ctr_x = anchors[:, 0] + 0.5 * a_width
        a_ctr_y = anchors[:, 1] + 0.5 * a_height

        pred_ctr_x = bbox_preds[:, 0] * a_width + a_ctr_x
        pred_ctr_y = bbox_preds[:, 1] * a_height + a_ctr_y
        pred_w = torch.exp(bbox_preds[:, 2]) * a_width
        pred_h = torch.exp(bbox_preds[:, 3]) * a_height

        decoded_boxes = torch.zeros_like(bbox_preds)
        decoded_boxes[:, 0] = pred_ctr_x - 0.5 * pred_w # x1
        decoded_boxes[:, 1] = pred_ctr_y - 0.5 * pred_h # y1
        decoded_boxes[:, 2] = pred_ctr_x + 0.5 * pred_w # x2
        decoded_boxes[:, 3] = pred_ctr_y + 0.5 * pred_h # y2
        return decoded_boxes

    def detect(self, frame):
        h_orig, w_orig, _ = frame.shape
        
        # 1. Preprocessing (Match training transform)
        img_resized = cv2.resize(frame, (224, 224))
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0)

        with torch.no_grad():
            cls_logits, bbox_preds = self.model(img_tensor)

        # 2. Extract Scores and Decode Boxes
        # cls_logits shape: [1, num_anchors, num_classes + 1]
        probs = torch.softmax(cls_logits[0], dim=-1)
        scores, labels = torch.max(probs[:, 1:], dim=-1) # Ignore background class at index 0
        labels = labels + 1 # Shift back to match background-inclusive indices

        decoded_boxes = self.decode_boxes(bbox_preds[0], self.anchors)

        # 3. Filter and NMS
        mask = scores > config.CONFIDENCE_THRESHOLD
        boxes = decoded_boxes[mask]
        scores = scores[mask]
        labels = labels[mask]

        keep = nms(boxes, scores, iou_threshold=0.45)
        
        detections = []
        annotated_frame = frame.copy()

        for i in keep:
            idx = i.item()
            # Rescale normalized coordinates to original frame size
            box = boxes[idx].numpy()
            x1, y1, x2, y2 = (box * [w_orig, h_orig, w_orig, h_orig]).astype(int)
            
            conf = scores[idx].item()
            cls_name = self.names[labels[idx].item()]

            # Drawing annotations manually
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"{cls_name} {conf:.2f}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            detections.append({
                "weapon_type": cls_name,
                "confidence": conf
            })

        return annotated_frame, detections