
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


def run_detection(image_path, confidence=None):

    # Use default confidence if not provided
    if confidence is None:
        confidence = DEFAULT_CONFIDENCE

    # Run object detection
    results = model.predict(
        source=image_path,
        conf=confidence,
        iou=DEFAULT_IOU,
        save=True
    )

    detections = []

    # Process YOLO results
    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            confidence_score = float(box.conf[0])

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

    # Calculate people count
    people_count = sum(
        1 for detection in detections
        if detection["class_name"] == "person"
    )

    # Check vehicle detection
    vehicle_detected = any(
        detection["class_name"] in VEHICLE_CLASSES
        for detection in detections
    )

    # Check person detection
    person_detected = people_count > 0

    # Apply business rules
    needs_review = (
        people_count > MAX_PEOPLE
        or (person_detected and vehicle_detected)
    )

    # Determine inspection status
    status = "needs_review" if needs_review else "new"

    return {
        "detections": detections,
        "people_count": people_count,
        "status": status,
        "model_name": MODEL_NAME
    }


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
