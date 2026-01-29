from ultralytics import YOLO
import config

class WeaponDetector:
    def __init__(self):
        self.model = YOLO(config.MODEL_PATH)

    def detect(self, frame):
        results = self.model(
            frame,
            conf=config.CONFIDENCE_THRESHOLD,
            verbose=False
        )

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
