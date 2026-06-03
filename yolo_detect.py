from ultralytics import YOLO
import os

MODEL_PATH = "runs/detect/train5/weights/best.pt"

CLASS_NAMES = [
    "caries",
    "deep_caries",
    "healthy",
    "lesion",
    "deep_lesion",
    "deeper_caries"
]

model = YOLO(MODEL_PATH)


def detect(image_path):
    if not os.path.exists(image_path):
        print("YOLO ERROR: image path not found ->", image_path)
        return "healthy", 0.0

    results = model.predict(
        source=image_path,
        conf=0.01,   # IMPORTANT: low threshold
        save=False,
        verbose=False
    )

    r = results[0]
    boxes = r.boxes

    if boxes is None or len(boxes) == 0:
        print("YOLO: no detections found")
        return "healthy", 0.0

    print(f"YOLO: found {len(boxes)} detections")

    best_box = max(boxes, key=lambda b: float(b.conf[0].item()))
    class_id = int(best_box.cls[0].item())
    confidence = float(best_box.conf[0].item()) * 100

    print(f"YOLO: best class_id={class_id}, confidence={confidence:.2f}%")

    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id], round(confidence, 2)

    return "unknown", round(confidence, 2)