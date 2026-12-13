
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "data" / "samples"
OUTPUT_DIR = BASE_DIR / "eval" / "outputs" / "failure_cases"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(BASE_DIR / "yolo11n.pt"))

FAILURE_CASES = [
    {
        "filename": "Gemini_Generated_Image_80cpjg80cpjg80cp (5).png",
        "actual": 7,
        "expected_predicted": 4
    },
    {
        "filename": "Gemini_Generated_Image_yf9z4dyf9z4dyf9z.png",
        "actual": 9,
        "expected_predicted": 7
    },
    {
        "filename": "pexels-iban-lopez-luna-2159602676-37785848.jpg",
        "actual": 5,
        "expected_predicted": 4
    }
]

for case in FAILURE_CASES:
    image_path = SAMPLES_DIR / case["filename"]

    results = model.predict(
        source=str(image_path),
        conf=0.25,
        iou=0.45,
        verbose=False
    )

    result = results[0]
    annotated_image = result.plot()

    predicted_count = sum(
        1
        for box in result.boxes
        if model.names[int(box.cls[0])] == "person"
    )

    title = (
        f"Actual: {case['actual']} | "
        f"Predicted: {predicted_count} | "
        f"Error: {abs(case['actual'] - predicted_count)}"
    )

    cv2.rectangle(
        annotated_image,
        (0, 0),
        (annotated_image.shape[1], 50),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated_image,
        title,
        (15, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    output_name = image_path.stem + "_failure.jpg"
    output_path = OUTPUT_DIR / output_name

    cv2.imwrite(str(output_path), annotated_image)

    print("Saved:", output_path)
    print("Actual:", case["actual"])
    print("Predicted:", predicted_count)
    print("-----------------------------")

print("All failure case images generated.")
