# Image Inspection API

## 1. Project Overview

The Image Inspection API is a REST API-based computer vision application designed to automate warehouse image inspections using a pretrained YOLO11n object detection model.

The application detects people and vehicles, applies warehouse safety rules, stores inspection results in PostgreSQL, and allows users to review, update, delete, and reanalyze inspection records.

## 2. Objectives

- Automate warehouse image inspections.
- Detect people and vehicles using computer vision.
- Identify potentially unsafe situations.
- Store inspection results in a database.
- Support CRUD operations through REST APIs.
- Allow human corrections to model predictions.
- Evaluate model performance at different confidence thresholds.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| FastAPI | REST API development |
| YOLO11n | Object detection |
| Ultralytics | YOLO model integration |
| PyTorch | Model inference |
| OpenCV | Image processing |
| Pillow | Image validation |
| PostgreSQL | Database |
| Neon | Cloud database hosting |
| SQLAlchemy | Object-relational mapping |
| pg8000 | PostgreSQL database driver |
| Pydantic | Request validation |
| Pytest | Automated testing |
| Uvicorn | ASGI server |

## 4. Application Architecture

The application follows the workflow below:

1. The user uploads an image through the FastAPI endpoint.
2. The application validates the image format, size, and content.
3. The original image is saved locally.
4. YOLO11n performs object detection.
5. Bounding boxes, class names, and confidence scores are extracted.
6. The application calculates the people count.
7. Warehouse safety rules determine the inspection status.
8. Inspection and detection records are stored in PostgreSQL.
9. The API returns the inspection results.

The model is loaded once during application initialization and reused for subsequent requests.

## 5. Business Rules

An inspection is marked as `needs_review` when:

- The detected people count exceeds the configured maximum people limit.
- At least one person and one supported vehicle are detected in the same image.

Supported vehicle classes:

- Car
- Truck
- Bus
- Motorcycle

The default maximum people count is 5.

Inspection statuses:

- `new`
- `needs_review`
- `reviewed`

The maximum people count and default model thresholds are configurable through environment variables.

## 6. Project Structure

```text
image_inspection-api/
├── app/
│   ├── main.py              # app start, table creation, /health
│   ├── db/
│   │   ├── database.py      # engine, session, get_db dependency
│   │   ├── models.py        # Inspection and Detection tables
│   │   └── crud.py          # all database queries
│   ├── ml/
│   │   └── yolo_model.py    # YOLO wrapper (loaded once) and business rule
│   ├── routes/
│   │   └── inspections.py   # endpoint handlers (HTTP only)
│   └── schemas/
│       └── inspection.py    # Pydantic request and response models
├── data/
│   ├── README.md            # image sources and licences
│   ├── ground_truth.csv
│   └── samples/
├── eval/
│   ├── evaluate.py
│   ├── benchmark.py
│   ├── create_failure_cases.py
│   └── outputs/
│       ├── evaluation_results.csv
│       └── failure_cases/
├── tests/
│   └── test_api.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 7. Installation and Setup

### Prerequisites

- Python 3.10 or above
- PostgreSQL database
- Internet connection for initial model download
- Git

### Create a virtual environment

```powershell
python -m venv venv
```

### Activate the virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file using `.env.example`.

```env
DATABASE_URL=postgresql+pg8000://USERNAME:PASSWORD@HOST/neondb
MAX_PEOPLE=5
DEFAULT_CONFIDENCE=0.25
DEFAULT_IOU=0.45
```

Replace the database connection details with valid PostgreSQL credentials.

The current database connection uses SSL for Neon PostgreSQL.

### Start the application (one command)

```powershell
python -m uvicorn app.main:app --reload
```

On startup the application creates any missing database tables and loads the YOLO model once. `yolo11n.pt` is downloaded automatically on the first run.

### Swagger Documentation

http://127.0.0.1:8000/docs

### Health Check

http://127.0.0.1:8000/health

## 8. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /inspections | Upload and analyze an image |
| GET | /inspections | List and filter inspections |
| GET | /inspections/{id} | Retrieve inspection details |
| GET | /inspections/{id}/image | Retrieve original or annotated image |
| PUT | /inspections/{id} | Update inspection information |
| PATCH | /detections/{id} | Correct a detection |
| DELETE | /detections/{id} | Delete an incorrect detection |
| POST | /inspections/{id}/reanalyze | Reanalyze an inspection |
| DELETE | /inspections/{id} | Delete an inspection |
| GET | /stats | Retrieve inspection statistics |
| GET | /health | Check application and model health |

## 9. API Usage Examples

The following examples use curl.exe on Windows PowerShell. Replace inspection and detection IDs with existing database records.

### Health Check

```powershell
curl.exe http://127.0.0.1:8000/health
```

### Create Inspection

```powershell
curl.exe -X POST "http://127.0.0.1:8000/inspections" -F "file=@data/samples/bus.jpg" -F "camera_name=Camera-01" -F "conf=0.25"
```

### Get All Inspections

```powershell
curl.exe "http://127.0.0.1:8000/inspections?limit=10&offset=0"
```

### Filter Inspections

```powershell
curl.exe "http://127.0.0.1:8000/inspections?status=needs_review&min_people=3&class_name=person"
```

### Get Inspection Details

```powershell
curl.exe http://127.0.0.1:8000/inspections/2
```

### Get Original Image

```powershell
curl.exe "http://127.0.0.1:8000/inspections/2/image?annotated=false" -o original.jpg
```

### Get Annotated Image

```powershell
curl.exe "http://127.0.0.1:8000/inspections/2/image?annotated=true" -o annotated.jpg
```

### Update Inspection

```powershell
'{"camera_name":"Camera-02","notes":"Manually reviewed","status":"reviewed"}' | curl.exe -X PUT "http://127.0.0.1:8000/inspections/2" -H "Content-Type: application/json" --data-binary "@-"
```

### Correct Detection

```powershell
'{"class_name":"car"}' | curl.exe -X PATCH "http://127.0.0.1:8000/detections/6" -H "Content-Type: application/json" --data-binary "@-"
```

Human-corrected detections are marked with `source=human`.

### Delete Detection

```powershell
curl.exe -X DELETE http://127.0.0.1:8000/detections/6
```

### Reanalyze Inspection

```powershell
curl.exe -X POST "http://127.0.0.1:8000/inspections/2/reanalyze?conf=0.50"
```

Reanalysis replaces model-generated detections while preserving human-corrected detections.

### Get Statistics

```powershell
curl.exe http://127.0.0.1:8000/stats
```

### Delete Inspection

```powershell
curl.exe -X DELETE http://127.0.0.1:8000/inspections/2
```

## 10. Database Design

PostgreSQL was selected because inspection and detection records have a structured one-to-many relationship.

### Inspections Table

- id
- filename
- camera_name
- status
- notes
- people_count
- conf_threshold
- model_name
- inference_ms
- created_at
- updated_at

### Detections Table

- id
- inspection_id
- class_name
- confidence
- x1
- y1
- x2
- y2
- source

One inspection can contain multiple detections.

SQLAlchemy manages database operations and relationships. Neon provides cloud-hosted PostgreSQL.

## 11. Input Validation

The application validates uploaded images using the following rules:

- Supported formats: JPEG and PNG.
- Maximum file size: 5 MB.
- Empty files are rejected.
- Corrupted images are rejected.
- Invalid confidence thresholds are rejected.
- Unknown inspection or detection IDs return HTTP 404.

## 12. Hardware Configuration

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| Processor | Intel Core i5-1135G7 @ 2.40 GHz |
| RAM | 7.73 GB |
| Python Version | 3.13.15 |
| PyTorch Version | 2.15.0+cpu |
| CUDA Available | False |
| Inference Device | CPU |
| Model | YOLO11n |

## 13. Model Inference Benchmark

The model was benchmarked on 20 images using a confidence threshold of 0.25 and an NMS IoU threshold of 0.45.

An initial warm-up prediction was performed before benchmarking.

| Metric | Result |
|---|---:|
| Total Images | 20 |
| Average Inference Time | 56.84 ms |
| Minimum Inference Time | 41.14 ms |
| Maximum Inference Time | 101.30 ms |

These measurements represent model inference time only. Image preprocessing, postprocessing, database operations, and API response overhead are excluded.

Run the benchmark using:

```powershell
python eval/benchmark.py
```

## 14. Model Evaluation

The pretrained YOLO11n model was evaluated on 20 manually labelled images, including synthetic warehouse images and real-world images.

Ground truth people counts are stored in:

`data/ground_truth.csv`

The model was evaluated using Mean Absolute Error (MAE) and exact-match accuracy.

### Evaluation Results

| Confidence | MAE | Exact Match Accuracy | Correct Images |
|---|---:|---:|---:|
| 0.25 | 0.40 | 75% | 15/20 |
| 0.50 | 0.60 | 65% | 13/20 |
| 0.70 | 1.25 | 50% | 10/20 |

The NMS IoU threshold was kept constant at 0.45.

The confidence threshold of 0.25 achieved the lowest MAE and highest exact-match accuracy on the evaluation dataset.

Therefore, 0.25 was selected as the default confidence threshold.

Run the evaluation using:

```powershell
python eval/evaluate.py
```

Detailed evaluation results are available in:

`eval/outputs/evaluation_results.csv`

## 15. Failure Case Analysis

### Failure Case 1: Partial Occlusion

- Actual people count: 7
- Predicted people count: 4
- Absolute error: 3

Some workers near warehouse equipment and forklifts were not detected. Partial occlusion and small apparent object size are likely contributing factors.

The model also incorrectly classified stacked packages as suitcases.

![Failure Case 1](eval/outputs/failure_cases/Gemini_Generated_Image_80cpjg80cpjg80cp%20%285%29_failure.jpg)

### Failure Case 2: Small Object Detection

- Actual people count: 9
- Predicted people count: 7
- Absolute error: 2

Two workers in the background were missed. Their distance from the camera and small apparent size are likely contributing factors.

A pallet truck was also incorrectly classified as a suitcase.

![Failure Case 2](eval/outputs/failure_cases/Gemini_Generated_Image_yf9z4dyf9z4dyf9z_failure.jpg)

### Failure Case 3: Partial Visibility

- Actual people count: 5
- Predicted people count: 4
- Absolute error: 1

A person at the left edge of the image was not detected. Most of the person's body was outside the image boundary.

Partial visibility likely contributed to the missed detection.

![Failure Case 3](eval/outputs/failure_cases/pexels-iban-lopez-luna-2159602676-37785848_failure.jpg)

Generate annotated failure-case images using:

```powershell
python eval/create_failure_cases.py
```

## 16. Machine Learning Concepts

### What is a confidence threshold?

A confidence threshold determines the minimum prediction confidence required to retain an object detection.

For example, when the confidence threshold is 0.50, detections with confidence scores below 0.50 are discarded.

### What is NMS IoU?

Non-Maximum Suppression (NMS) removes redundant overlapping bounding boxes.

Intersection over Union (IoU) measures the overlap between two bounding boxes.

When overlapping predictions exceed the configured NMS IoU threshold, lower-confidence redundant predictions may be suppressed.

The default NMS IoU threshold is 0.45.

### How does increasing confidence affect precision and recall?

Increasing the confidence threshold generally removes low-confidence detections.

This may increase precision by reducing false positives, but it may decrease recall by removing valid detections.

The ground truth has people counts per image, not boxes, so true precision and recall cannot be computed exactly. The table below uses the counts as a proxy, built from `eval/outputs/evaluation_results.csv` (20 images, 80 people in total):

| Confidence | People predicted (of 80) | Count recall ≈ predicted / actual | Images over-counted (extra people) | Images under-counted (missed people) | MAE | Exact Match |
|---|---:|---:|---:|---:|---:|---:|
| 0.25 | 72 | 90% | 0 | 5 | 0.40 | 75% |
| 0.50 | 68 | 85% | 0 | 7 | 0.60 | 65% |
| 0.70 | 55 | 69% | 0 | 10 | 1.25 | 50% |

What the table shows:

- **Recall falls** as the threshold rises: the model finds 72, then 68, then 55 of the 80 people, and the number of images with missed people doubles from 5 to 10.
- **Precision is already high** at 0.25: no image is over-counted at any threshold, so raising the threshold removes no false positives here. It only throws away real people.
- So on this dataset a higher threshold buys no extra precision and costs a lot of recall. This is why 0.25 is the default.

### What does YOLO output for one image, and what does the code do with it?

`model.predict()` returns a list with one `Results` object per image. Its `boxes` attribute holds N detections that have already passed the confidence threshold and NMS:

- `boxes.xyxy`: an N×4 tensor of box corners `(x1, y1, x2, y2)` in pixels of the original image
- `boxes.conf`: N confidence scores between 0 and 1
- `boxes.cls`: N class ids from the 80 COCO classes (e.g. `0` = person, `5` = bus)
- `results[0].speed`: preprocess, inference and postprocess time in ms

What `run_detection()` in `app/ml/yolo_model.py` does before saving:

1. Converts each class id to its name with `model.names` (e.g. `0` → `"person"`).
2. Converts each box's tensors to plain Python floats and builds a dict `{class_name, confidence, x1, y1, x2, y2, source: "model"}`.
3. Applies the business rule in `evaluate_status()`: counts `person` boxes, checks for any vehicle class (car, truck, bus, motorcycle), and sets `needs_review` if people > `MAX_PEOPLE` or a person and a vehicle are both present.
4. The route measures the wall-clock time of this call as `inference_ms`. `app/db/crud.py` then saves one `Inspection` row and one `Detection` row per box in a single transaction.

### What is MAE?

Mean Absolute Error is the average absolute difference between actual and predicted people counts.

A lower MAE indicates better people-count prediction performance.

### What is Exact Match Accuracy?

Exact-match accuracy is the percentage of images for which the predicted people count exactly matches the manually labelled people count.

## 17. Automated Testing

Pytest and FastAPI TestClient are used for automated API testing.

A pytest fixture uploads `data/samples/bus.jpg` to create a fresh inspection for each test that needs one, and deletes it afterwards. The tests do not depend on existing records.

The 12 tests cover:

| Area | Tests |
|---|---|
| Create | upload bus.jpg → 201, 4 people, `needs_review`, inference time stored |
| Read | list inspections, get one by id, filter by status, health check |
| Update | PUT camera name / notes / status; PATCH a detection (marked `source=human`, people count updated) |
| Delete | DELETE inspection → 204 then 404; DELETE a detection (people count updated) |
| Reanalyze | re-run at conf 0.25 keeps the correct people count and status |
| Errors | unknown id → 404, `.txt` upload → 415, corrupted `.jpg` → 422 |

Run tests using:

```powershell
python -m pytest tests -v
```

Result: 12 passed.

The tests use the database configured in `.env`; they create and delete their own records.

## 18. Model Limitations

- Difficulty detecting partially occluded people.
- Reduced performance for small and distant objects.
- Missed detections for partially visible people.
- Misclassification of warehouse-specific equipment.
- The pretrained COCO model does not include a dedicated forklift class.
- Reanalysis may generate overlapping model detections for previously human-corrected objects.
- The evaluation dataset is small and includes synthetic images.
- Model performance has not been validated for production safety applications.

## 19. Assumptions

- "Person" and "vehicle" use the pretrained COCO classes: `person`, and `car`, `truck`, `bus`, `motorcycle`. Forklifts and pallet trucks have no COCO class, so they are not counted as vehicles.
- `inference_ms` stored in the database is the wall-clock time of `run_detection()`, including YOLO pre- and post-processing. The benchmark in section 13 reports model-only inference time, so the stored value is a little higher.
- The ground-truth people counts were made by hand; a person counts if any clearly recognisable part of them is visible.
- On reanalysis, human-corrected detections are kept as they are, even if a new model detection overlaps the same object.
- A detection's class can be changed to any string; it is not restricted to COCO class names.
- An inspection manually set to `reviewed` keeps that status when detections are corrected or the image is reanalyzed; people count is still updated.
- The annotated image (`annotated=true`) is drawn by running the model again at the inspection's stored threshold, so it shows model boxes, not human corrections.
- Uploaded images are stored on the local disk in `uploads/`; only the file name is stored in the database.
- The file type is checked by extension (`.jpg`, `.jpeg`, `.png`) and the content is checked with Pillow, so a corrupt file returns 422 instead of crashing.

## 20. Future Improvements

- Fine-tune YOLO using warehouse-specific images.
- Add forklift-specific object detection.
- Improve small-object detection using higher image resolution.
- Evaluate precision, recall, F1-score, and mAP using bounding-box annotations.
- Run tests against a separate test database.
- Add a Dockerfile and docker-compose.yml (API + PostgreSQL).
- Draw annotated images from the stored (human-corrected) detections instead of re-running the model.
- Add authentication and authorization.
- Improve reconciliation of human and model detections.
- Introduce cloud-based image storage.
- Evaluate the model on a larger real-world dataset.

## 21. AI Assistance Declaration

- **ChatGPT**: application architecture guidance, code generation, debugging, testing guidance and documentation.
- **Claude Code**: code comments and docstrings; review of the project against the assessment requirements; separating database queries into `app/db/crud.py`; Pydantic response schemas; creating tables at startup; pinning `requirements.txt`; fixing the people-count refresh after deleting a detection and after reanalysis (with two new tests); README and `data/README.md` updates.
- **Gemini and ChatGPT**: generated some of the evaluation images (see `data/README.md`).

The application was implemented and executed locally, and API responses, database connectivity, model evaluation, and benchmark results were verified during development.

## 22. Conclusion

The Image Inspection API demonstrates the integration of a pretrained computer vision model with FastAPI and PostgreSQL.

The application supports image inspection, object detection, safety-rule evaluation, CRUD operations, human corrections, and model reanalysis.

On the 20-image evaluation dataset, YOLO11n achieved 75% exact-match people-count accuracy with an MAE of 0.40 at a confidence threshold of 0.25.

The average CPU model inference time was 56.84 milliseconds.

Automated test results: 12 passed, 0 failed (see section 17).