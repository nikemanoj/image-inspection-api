"""
People counting accuracy evaluation.

Compares YOLO's predicted people count with the true count in
data/ground_truth.csv at several confidence thresholds. Prints the MAE
(mean absolute error) and exact-match accuracy for each threshold, and
saves per-image results to eval/outputs/evaluation_results.csv.

Run with:  python eval/evaluate.py
"""

import csv
from pathlib import Path

from ultralytics import YOLO

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "data" / "samples"
GROUND_TRUTH_FILE = BASE_DIR / "data" / "ground_truth.csv"
OUTPUT_DIR = BASE_DIR / "eval" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model configuration
MODEL_NAME = "yolo11n.pt"
IOU_THRESHOLD = 0.45
CONFIDENCE_LEVELS = [0.25, 0.50, 0.70]

# Load model only once
model = YOLO(str(BASE_DIR / MODEL_NAME))


def load_ground_truth():
    """
    Read data/ground_truth.csv.

    Returns:
        dict mapping image filename -> true number of people in that image.
    """
    ground_truth = {}

    # utf-8-sig strips the BOM that Excel adds to CSV files
    with open(GROUND_TRUTH_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            filename = row["filename"].strip()
            people_count = int(row["people_count"])

            ground_truth[filename] = people_count

    return ground_truth


def predict_people_count(image_path, confidence):
    """
    Run YOLO on one image and count the detections classified as "person".

    Args:
        image_path: Path to the image file.
        confidence: Minimum confidence score (0-1) for a detection to count.

    Returns:
        int: number of people detected.
    """
    results = model.predict(
        source=str(image_path),
        conf=confidence,
        iou=IOU_THRESHOLD,
        verbose=False
    )

    people_count = 0

    for result in results:
        for box in result.boxes:
            # Convert the numeric class id into a readable name
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name == "person":
                people_count += 1

    return people_count


def evaluate():
    """
    Evaluate people counting at every threshold in CONFIDENCE_LEVELS.

    For each threshold, predicts the people count for every ground truth
    image, prints each image's error and a summary (MAE and exact-match
    accuracy), then writes all per-image rows to evaluation_results.csv.

    Raises:
        FileNotFoundError: if an image listed in the CSV is missing from data/samples/.
    """
    ground_truth = load_ground_truth()

    # One row per (image, confidence) pair, written to CSV at the end
    all_results = []

    for confidence in CONFIDENCE_LEVELS:

        absolute_errors = []
        exact_matches = 0

        print(f"\nEvaluating confidence: {confidence}")

        for filename, actual_count in ground_truth.items():

            image_path = SAMPLES_DIR / filename

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            predicted_count = predict_people_count(
                image_path,
                confidence
            )

            # How far off the prediction is, ignoring direction
            error = abs(actual_count - predicted_count)

            absolute_errors.append(error)

            if actual_count == predicted_count:
                exact_matches += 1

            all_results.append({
                "filename": filename,
                "confidence": confidence,
                "actual_count": actual_count,
                "predicted_count": predicted_count,
                "absolute_error": error
            })

            print(
                f"{filename}: Actual={actual_count}, "
                f"Predicted={predicted_count}, Error={error}"
            )

        total_images = len(ground_truth)

        # MAE: average number of people the count is off by, per image
        mae = sum(absolute_errors) / total_images

        # Percentage of images where the count is exactly right
        accuracy = (exact_matches / total_images) * 100

        print("\n========== SUMMARY ==========")
        print("Confidence:", confidence)
        print("Total Images:", total_images)
        print("MAE:", round(mae, 3))
        print("Exact Match Accuracy:", round(accuracy, 2), "%")

    # Save detailed evaluation results
    output_file = OUTPUT_DIR / "evaluation_results.csv"

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "filename",
            "confidence",
            "actual_count",
            "predicted_count",
            "absolute_error"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\nEvaluation completed!")
    print("Results saved at:", output_file)


if __name__ == "__main__":
    evaluate()
