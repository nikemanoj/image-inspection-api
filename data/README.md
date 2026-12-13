# Evaluation Dataset

## Dataset Overview

The evaluation dataset contains 20 images used to evaluate the people-counting performance of the pretrained YOLO11n model.

## Image Sources

- AI-generated warehouse images created using Gemini and ChatGPT.
- Real-world images obtained from Pexels.
- Sample bus image provided by Ultralytics.

## Ground Truth

The `ground_truth.csv` file contains manually labelled people counts for each evaluation image.

Columns:

- `filename`: Name of the image file.
- `people_count`: Manually counted number of people in the image.

## Evaluation Configuration

- Total images: 20
- Model: YOLO11n
- Confidence thresholds: 0.25, 0.50, 0.70
- NMS IoU threshold: 0.45
- Evaluation metrics: MAE and Exact Match Accuracy

## Dataset Limitations

- Limited dataset size.
- Combination of synthetic and real-world images.
- Different lighting conditions and camera perspectives.
- Partial occlusion and distant people.
- No manually annotated bounding boxes.

The dataset is intended for assessment and demonstration purposes, not production safety validation.

## Image Usage

Third-party images remain subject to their respective source licenses and usage conditions.