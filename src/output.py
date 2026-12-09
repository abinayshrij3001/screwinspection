from ultralytics import YOLO
from sklearn.cluster import KMeans
import numpy as np
from collections import Counter

model = YOLO(
    r"runs/detect/train/weights/best.pt"
)

results = model.predict(
    source=r"dataset/test",
    conf=0.25,
    save=True
)

lengths = []
black_count = 0

for result in results:

    boxes = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    for box, cls_id in zip(boxes, classes):

        if int(cls_id) == 1:  # black screw
            black_count += 1
            continue

        x1, y1, x2, y2 = box

        width = x2 - x1
        height = y2 - y1

        length = max(width, height)

        lengths.append(length)

lengths = np.array(lengths)

# KMeans for Short vs Long screw
X = lengths.reshape(-1, 1)

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans.fit(X)

centers = sorted(
    kmeans.cluster_centers_.flatten()
)

threshold = np.mean(centers)

short_count = np.sum(lengths <= threshold)
long_count = np.sum(lengths > threshold)

print("\n========== FINAL REPORT ==========\n")

print(f"Short Screws : {short_count}")
print(f"Long Screws  : {long_count}")
print(f"Black Screws : {black_count}")

print(
    f"\nTOTAL SCREWS : "
    f"{short_count + long_count + black_count}"
)