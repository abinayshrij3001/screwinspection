# Screw Classification, Detection & Counting System

## Project Overview

This project implements an automated computer vision pipeline for:

- Screw Detection
- Screw Classification
- Screw Counting

The system was developed using **YOLOv8** and trained on a custom screw dataset annotated using **Roboflow**.

---

# Objective

Given an input image containing multiple screws, the system:

1. Detects every screw present.
2. Classifies screws into different categories.
3. Counts screws per category.
4. Reports the total screw count.

---

# Dataset

## Dataset Split

| Dataset | Images |
|----------|----------|
| Training | 25 |
| Testing | 6 |
| Validation | 6 |
| Total | 37 |

---

# Data Annotation

Images were annotated using **Roboflow**.

Annotated classes:

- Screw
- Black Screw

Additional classification into:

- Short Screw
- Long Screw

was performed automatically using screw length estimation from bounding box dimensions and K-Means clustering.

---

# Methodology

## Step 1: Annotation

- Dataset uploaded to Roboflow.
- Bounding boxes drawn around each screw.
- Classes assigned.

---

## Step 2: Model Training

YOLOv8 Object Detection model was trained for:

```text
Epochs: 100
Image Size: 640 × 640
```

Model Used:

```python
YOLO("yolov8n.pt")
```

Generated Model:

```text
runs/detect/train/weights/best.pt
```

---

## Step 3: Detection

YOLO detects:

- Screw
- Black Screw

Example prediction:

```text
65 Screws
22 Black Screws
```

---

## Step 4: Screw Length Analysis

For normal screws:

1. Bounding boxes were extracted.
2. Width and height were calculated.
3. Screw length estimated using:

```python
length = max(width, height)
```

---

## Step 5: Screw Classification

K-Means clustering was used to automatically divide screws into:

- Short Screws
- Long Screws

```python
KMeans(n_clusters=2)
```

Cluster centers were used to compute the classification threshold.

---

# Performance Metrics

## Validation Results

| Metric | Score |
|----------|----------|
| Precision | 95.5% |
| Recall | 92.3% |
| mAP@50 | 94.2% |
| mAP@50-95 | 81.7% |

---

# Final Detection Results

## Screw Counts

| Screw Type | Count |
|------------|--------|
| Short Screws | 186 |
| Long Screws | 93 |
| Black Screws | 106 |
| **Total Screws** | **385** |

---

# Output Images

Predicted images with bounding boxes are stored in:

```text
runs/detect/predict-2/
```

Each output image contains:

- Detected screw locations
- Bounding boxes
- Classification labels

---

# Folder Structure

```text
ScrewInspection/
│
├── dataset/
│   ├── train/
│   ├── test/
│   └── valid/
│
├── runs/
│   └── detect/
│       ├── train/
│       └── predict-2/
│
├── src/
│   ├── train.py
│   ├── predict.py
│   └── output.py
│
└── README.md
```

---

# Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- Scikit-Learn
- Roboflow

---

# Conclusion

The developed system successfully performs:

✅ Screw Detection

✅ Screw Classification

✅ Screw Counting

✅ Automated Reporting

The trained YOLOv8 model achieved strong detection accuracy and successfully counted all screw categories across the validation dataset.

---

# Final Output Summary

```text
Short Screws : 186
Long Screws  : 93
Black Screws : 106

TOTAL SCREWS : 385
```
