"""
YOLO model wrapper.

Loads the YOLO11n model once when the module is imported and provides
run_detection(), which detects objects in an image and applies the
business rules that decide whether an inspection needs human review.

Settings come from the .env file:
- MAX_PEOPLE:         more people than this marks the image "needs_review"
- DEFAULT_CONFIDENCE: minimum confidence for a detection to be kept
- DEFAULT_IOU:        IoU threshold used to merge overlapping boxes (NMS)
"""

import os
from dotenv import load_dotenv
from ultralytics import YOLO

# Load environment variables
load_dotenv()

# Configuration
MAX_PEOPLE = int(os.getenv("MAX_PEOPLE", 5))
DEFAULT_CONFIDENCE = float(os.getenv("DEFAULT_CONFIDENCE", 0.25))
DEFAULT_IOU = float(os.getenv("DEFAULT_IOU", 0.45))

# Vehicle classes
VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle"]

# Load YOLO model only once
MODEL_NAME = "yolo11n.pt"
model = YOLO(MODEL_NAME)


def evaluate_status(class_names):
    """
    Apply the business rule to a list of detected class names.

    An image needs review when there are more than MAX_PEOPLE people, or
    when a person and a vehicle (VEHICLE_CLASSES) appear in the same image.

    Args:
        class_names: iterable of class names, e.g. ["person", "bus"].

    Returns:
        tuple (people_count, status) where status is "needs_review" or "new".
    """
    class_names = list(class_names)

    # Calculate people count
    people_count = sum(
        1 for name in class_names
        if name == "person"
    )

    # Check vehicle and person detection
    vehicle_detected = any(
        name in VEHICLE_CLASSES
        for name in class_names
    )
    person_detected = people_count > 0

    # Apply business rules: too many people, or people near vehicles (safety risk)
    needs_review = (
        people_count > MAX_PEOPLE
        or (person_detected and vehicle_detected)
    )

    status = "needs_review" if needs_review else "new"

    return people_count, status


def run_detection(image_path, confidence=None):
    """
    Run YOLO object detection on one image and decide its inspection status.

    Args:
        image_path: Path to the image file.
        confidence: Minimum confidence score (0-1) for a detection to be kept.
            Uses DEFAULT_CONFIDENCE when not given.

    Returns:
        dict with:
        - detections:   list of dicts (class_name, confidence, x1, y1, x2, y2, source)
        - people_count: number of "person" detections
        - status:       "needs_review" if there are more than MAX_PEOPLE people,
                        or a person and a vehicle in the same image; otherwise "new"
        - model_name:   name of the YOLO model file used
    """

    # Use default confidence if not provided
    if confidence is None:
        confidence = DEFAULT_CONFIDENCE

    # Run object detection (save=True also writes an annotated copy under runs/)
    results = model.predict(
        source=image_path,
        conf=confidence,
        iou=DEFAULT_IOU,
        save=True
    )

    detections = []

    # Process YOLO results: turn every bounding box into a plain dict
    for result in results:

        for box in result.boxes:

            # Convert the numeric class id into a readable name, e.g. 0 -> "person"
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            confidence_score = float(box.conf[0])

            # Box corners in pixels: top-left (x1, y1), bottom-right (x2, y2)
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detection = {
                "class_name": class_name,
                "confidence": confidence_score,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "source": "model"
            }

            detections.append(detection)

    # Count people and decide the status using the business rule
    people_count, status = evaluate_status(
        detection["class_name"] for detection in detections
    )

    return {
        "detections": detections,
        "people_count": people_count,
        "status": status,
        "model_name": MODEL_NAME
    }


# Quick manual test: python -m app.ml.yolo_model (expects bus.jpg in the current folder)
if __name__ == "__main__":

    image_path = "bus.jpg"

    result = run_detection(image_path)

    print("\n========== INSPECTION RESULTS ==========")
    print("Model:", result["model_name"])
    print("People Count:", result["people_count"])
    print("Total Detections:", len(result["detections"]))
    print("Status:", result["status"])

    print("\n========== DETECTION DETAILS ==========")

    for detection in result["detections"]:
        print(detection)
