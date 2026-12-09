from ultralytics import YOLO

model = YOLO(
    r"runs/detect/train/weights/best.pt"
)

results = model.predict(
    source=r"dataset/test",
    save=True,
    conf=0.25
)

print("Prediction completed!")