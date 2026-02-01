# config.py
MODEL_PATH = r"ssd_resnet50\best_checkpoint.pth"
CONFIDENCE_THRESHOLD = 0.4

# For YOLO model
WEAPON_CLASSES = ["knife", "gun"]

# SSD weapon classes (training-time match)
WEAPON_CLASSES = ["knife", "pistol", "rifle", "shotgun"]

# SSD model
NUM_CLASSES = 4         
ANCHORS_PER_CELL = 6
