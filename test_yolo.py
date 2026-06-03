from ultralytics import YOLO

MODEL_PATH = "runs/detect/train5/weights/best.pt"
IMAGE_PATH = input("Enter image path: ").strip().replace('"', "")

model = YOLO(MODEL_PATH)

results = model.predict(
    source=IMAGE_PATH,
    conf=0.01,
    save=True,
    verbose=True
)

r = results[0]
boxes = r.boxes

print("\n=== YOLO TEST RESULT ===")

if boxes is None or len(boxes) == 0:
    print("NO DETECTIONS FOUND")
else:
    print(f"Detections found: {len(boxes)}")
    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item()) * 100
        print(f"{i+1}. class_id={cls_id}, confidence={conf:.2f}%")

print("\nSaved prediction image in runs/detect/predict")