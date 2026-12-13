
import csv
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "data" / "samples"
GROUND_TRUTH = BASE_DIR / "data" / "ground_truth.csv"

model = YOLO(str(BASE_DIR / "yolo11n.pt"))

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

print("\n========== BENCHMARK RESULTS ==========")
print("Model: YOLO11n")
print("Device: CPU")
print("Total Images:", len(inference_times))
print(f"Average Inference Time: {average:.2f} ms")
print(f"Minimum Inference Time: {min(inference_times):.2f} ms")
print(f"Maximum Inference Time: {max(inference_times):.2f} ms")
