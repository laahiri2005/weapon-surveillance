# config.py
MODEL_PATH = "models/knives_best3.pt"
CONFIDENCE_THRESHOLD = 0.4

# For YOLO model
WEAPON_CLASSES = ["knife", "gun"]

# For SSD model
NUM_CLASSES = 7
ANCHORS_PER_CELL = 6
CLASS_MAPS = {
        1: "vehicles-and-traffic-signals",
        2: "bike",
        3: "bus",
        4: "car",
        5: "person",
        6: "motorcycle",
        7: "truck",
    }