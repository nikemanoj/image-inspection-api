# Evaluation Dataset

## Dataset Overview

The evaluation dataset contains 20 images used to evaluate the people-counting performance of the pretrained YOLO11n model.

## Image Sources and Licences

All images are in `samples/`. No confidential or company data is used.

| Image set | Files | Count | Source | Licence |
|---|---|---:|---|---|
| Pexels photos | `pexels-*.jpg` | 7 | [pexels.com](https://www.pexels.com); the photographer name and photo id are in each file name | [Pexels License](https://www.pexels.com/license/): free to use, no attribution required |
| Gemini images | `Gemini_Generated_Image_*.png` | 10 | Generated with Google Gemini for this assessment | AI-generated, no third-party rights; use governed by the Google Gemini terms of service |
| ChatGPT images | `Modern Warehouse Team Portrait.png`, `Warehouse Team of Ten at Work.png` | 2 | Generated with ChatGPT (OpenAI) for this assessment | AI-generated, no third-party rights; use governed by the OpenAI terms of use |
| Ultralytics sample | `bus.jpg` | 1 | Ultralytics sample image (`ultralytics/assets/bus.jpg`) | Distributed with the Ultralytics repository under AGPL-3.0 |
| **Total** | | **20** | | |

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