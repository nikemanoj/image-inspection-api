"""
Inference speed benchmark.

Runs YOLO11n on CPU over every image listed in data/ground_truth.csv and
prints the inference time for each image, plus the average, minimum and
maximum time.

Run with:  python eval/benchmark.py
"""

import csv
from pathlib import Path
from ultralytics import YOLO

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "data" / "samples"
GROUND_TRUTH = BASE_DIR / "data" / "ground_truth.csv"

# Load the model once
model = YOLO(str(BASE_DIR / "yolo11n.pt"))

# Build the list of image paths from the filename column of the ground truth CSV
# (utf-8-sig strips the BOM that Excel adds to CSV files)
with open(GROUND_TRUTH, encoding="utf-8-sig") as file:
    images = [
        SAMPLES_DIR / row["filename"].strip()
        for row in csv.DictReader(file)
    ]

# Warm-up to avoid initial model startup overhead
model.predict(
    str(images[0]),
    conf=0.25,
    iou=0.45,
    device="cpu",
    verbose=False
)

inference_times = []

# Time each image; speed["inference"] is the model's own inference time
# in milliseconds (it does not include pre/post-processing)
for image in images:

    results = model.predict(
        source=str(image),
        conf=0.25,
        iou=0.45,
        device="cpu",
        verbose=False
    )

    inference_ms = results[0].speed["inference"]
    inference_times.append(inference_ms)

    print(f"{image.name}: {inference_ms:.2f} ms")

average = sum(inference_times) / len(inference_times)

# Print the summary
print("\n========== BENCHMARK RESULTS ==========")
print("Model: YOLO11n")
print("Device: CPU")
print("Total Images:", len(inference_times))
print(f"Average Inference Time: {average:.2f} ms")
print(f"Minimum Inference Time: {min(inference_times):.2f} ms")
print(f"Maximum Inference Time: {max(inference_times):.2f} ms")
