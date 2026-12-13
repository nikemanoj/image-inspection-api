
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
    ground_truth = {}

    with open(GROUND_TRUTH_FILE, "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            filename = row["filename"].strip()
            people_count = int(row["people_count"])

            ground_truth[filename] = people_count

    return ground_truth


def predict_people_count(image_path, confidence):
    results = model.predict(
        source=str(image_path),
        conf=confidence,
        iou=IOU_THRESHOLD,
        verbose=False
    )

    people_count = 0

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name == "person":
                people_count += 1

    return people_count


def evaluate():
    ground_truth = load_ground_truth()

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

        mae = sum(absolute_errors) / total_images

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
