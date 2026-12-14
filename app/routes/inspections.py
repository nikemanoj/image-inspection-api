"""
All API endpoints for inspections, detections and statistics.

This layer only handles HTTP: input validation, file handling and error
responses. Database work is in app/db/crud.py and the YOLO model and
business rule are in app/ml/yolo_model.py.

Endpoints:
 1. POST   /inspections                    upload an image and run YOLO
 2. GET    /inspections                    list inspections (filters + paging)
 3. GET    /inspections/{id}               one inspection with its detections
 4. GET    /inspections/{id}/image         original or annotated image
 5. PUT    /inspections/{id}               update camera name, notes, status
 6. PATCH  /detections/{id}                correct a detection's class
 7. DELETE /detections/{id}                delete a false positive detection
 8. POST   /inspections/{id}/reanalyze     run YOLO again on the stored image
 9. DELETE /inspections/{id}               delete inspection and its image files
10. GET    /stats                          overall statistics
"""

from datetime import datetime
from pathlib import Path
from io import BytesIO
import uuid
import logging
import time

import cv2
from PIL import Image

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    Query,
    Depends,
    HTTPException
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db import crud
from app.db.database import get_db
from app.db.models import Inspection
from app.schemas.inspection import (
    UpdateInspectionRequest,
    UpdateDetectionRequest,
    InspectionOut,
    InspectionDetailOut,
    InspectionListOut,
    InspectionCreateOut,
    InspectionUpdateOut,
    DetectionOut,
    DetectionUpdateOut,
    ReanalyzeOut,
    StatsOut
)
from app.ml.yolo_model import (
    run_detection,
    model,
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU
)


router = APIRouter()
logger = logging.getLogger(__name__)

# Folder where uploaded images (and annotated copies) are stored
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Maximum upload size: 5 MB
MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# Valid values for Inspection.status
ALLOWED_STATUSES = ["new", "needs_review", "reviewed"]


# =====================================
# HELPERS
# =====================================

def get_inspection_or_404(db: Session, inspection_id: int) -> Inspection:
    """Return the inspection, or raise HTTP 404 if it does not exist."""
    inspection = crud.get_inspection(db, inspection_id)

    if not inspection:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found"
        )

    return inspection


def validate_confidence(conf: float):
    """Raise HTTP 422 unless 0 < conf <= 1."""
    if not 0 < conf <= 1:
        raise HTTPException(
            status_code=422,
            detail="Confidence must be between 0 and 1"
        )


def timed_detection(image_path: Path, conf: float) -> tuple[dict, float]:
    """
    Run YOLO on an image and measure how long it takes.

    Returns:
        tuple (run_detection() result, elapsed time in milliseconds).
    """
    start_time = time.perf_counter()

    result = run_detection(
        str(image_path),
        confidence=conf
    )

    inference_ms = (
        time.perf_counter() - start_time
    ) * 1000

    return result, inference_ms


# =====================================
# 1. POST /inspections
# UPLOAD IMAGE AND RUN YOLO
# =====================================

@router.post(
    "/inspections",
    status_code=201,
    response_model=InspectionCreateOut
)
async def create_inspection(
    file: UploadFile = File(...),
    camera_name: str | None = Form(None),
    conf: float = Form(DEFAULT_CONFIDENCE),
    db: Session = Depends(get_db)
):
    """
    Upload an image, run YOLO on it and save the inspection.

    Form fields:
        file:        JPG, JPEG or PNG image, up to 5 MB
        camera_name: optional name of the camera that took the image
        conf:        confidence threshold between 0 and 1

    Validates the file, saves it under uploads/ with a unique name, runs
    detection, then stores the inspection and all its detections in one
    transaction. On any failure the transaction is rolled back and the
    saved file is deleted.

    Errors: 415 wrong file type, 413 file too large, 422 invalid input or
    corrupted image, 500 detection or database failure.
    """

    # --- Validate the upload before doing any work ---
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    validate_confidence(conf)

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=422,
            detail="Uploaded file is empty"
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB"
        )

    # Check the bytes are a real image, not just a file with an image extension
    try:
        Image.open(BytesIO(contents)).verify()
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Invalid or corrupted image"
        )

    # Use a random UUID as the file name so uploads never overwrite each other
    unique_filename = f"{uuid.uuid4()}{extension}"
    image_path = UPLOAD_DIR / unique_filename

    try:
        with open(image_path, "wb") as image_file:
            image_file.write(contents)

        result, inference_ms = timed_detection(image_path, conf)

        inspection = crud.create_inspection(
            db,
            filename=unique_filename,
            camera_name=camera_name,
            conf=conf,
            result=result,
            inference_ms=inference_ms
        )

        return {
            "message": "Inspection created successfully",
            "inspection_id": inspection.id,
            "filename": inspection.filename,
            "camera_name": inspection.camera_name,
            "status": inspection.status,
            "people_count": inspection.people_count,
            "conf_threshold": inspection.conf_threshold,
            "model_name": inspection.model_name,
            "inference_ms": inspection.inference_ms,
            "total_detections": len(result["detections"])
        }

    except Exception as e:
        # Undo database changes and remove the saved file so nothing is left half-done
        db.rollback()

        if image_path.exists():
            image_path.unlink()

        logger.exception("Inspection creation failed")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================
# 2. GET /inspections
# GET ALL INSPECTIONS
# =====================================

@router.get("/inspections", response_model=InspectionListOut)
def get_inspections(
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status: str | None = None,
    class_name: str | None = None,
    min_people: int | None = Query(None, ge=0),
    created_after: datetime | None = None,
    db: Session = Depends(get_db)
):
    """
    List inspections, newest first, with optional filters and pagination.

    Query parameters:
        limit, offset:  page size (1-100) and how many records to skip
        status:         only inspections with this status
        class_name:     only inspections with at least one detection of this class
        min_people:     only inspections with at least this many people
        created_after:  only inspections created on or after this date/time

    Returns the total number of matching records plus the requested page.
    """
    total_records, inspections = crud.list_inspections(
        db,
        limit=limit,
        offset=offset,
        status=status,
        class_name=class_name,
        min_people=min_people,
        created_after=created_after
    )

    return {
        "total_records": total_records,
        "limit": limit,
        "offset": offset,
        "inspections": inspections
    }


# =====================================
# 3. GET /inspections/{id}
# GET SINGLE INSPECTION
# =====================================

@router.get(
    "/inspections/{inspection_id}",
    response_model=InspectionDetailOut
)
def get_inspection(
    inspection_id: int,
    db: Session = Depends(get_db)
):
    """
    Get one inspection with all of its detections.

    Returns 404 if the inspection does not exist.
    """
    inspection = get_inspection_or_404(db, inspection_id)

    detections = crud.get_detections(db, inspection_id)

    # Inspection fields plus its detections, ordered by id
    return InspectionDetailOut(
        **InspectionOut.model_validate(inspection).model_dump(),
        detections=[
            DetectionOut.model_validate(item)
            for item in detections
        ]
    )


# =====================================
# 4. GET /inspections/{id}/image
# ORIGINAL OR ANNOTATED IMAGE
# =====================================

@router.get("/inspections/{inspection_id}/image")
def get_inspection_image(
    inspection_id: int,
    annotated: bool = False,
    db: Session = Depends(get_db)
):
    """
    Return the inspection's image file.

    With annotated=false (default) returns the original upload. With
    annotated=true runs YOLO again at the inspection's confidence threshold,
    draws the bounding boxes, saves the result as <name>_annotated.jpg in
    uploads/ and returns it.

    Errors: 404 if the inspection or image file is missing,
    500 if the annotated image cannot be created.
    """
    inspection = get_inspection_or_404(db, inspection_id)

    original_path = UPLOAD_DIR / inspection.filename

    if not original_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Image file not found"
        )

    if not annotated:
        return FileResponse(original_path)

    try:
        results = model.predict(
            source=str(original_path),
            conf=inspection.conf_threshold,
            iou=DEFAULT_IOU
        )

        # plot() returns a copy of the image with boxes and labels drawn on it
        annotated_image = results[0].plot()

        annotated_path = (
            UPLOAD_DIR /
            f"{original_path.stem}_annotated.jpg"
        )

        success = cv2.imwrite(
            str(annotated_path),
            annotated_image
        )

        if not success:
            raise RuntimeError("Could not save annotated image")

        return FileResponse(annotated_path)

    except Exception as e:
        logger.exception("Annotated image generation failed")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================
# 5. PUT /inspections/{id}
# UPDATE INSPECTION
# =====================================

@router.put(
    "/inspections/{inspection_id}",
    response_model=InspectionUpdateOut
)
def update_inspection(
    inspection_id: int,
    request: UpdateInspectionRequest,
    db: Session = Depends(get_db)
):
    """
    Update an inspection's camera name, notes and/or status.

    Only fields sent in the request body are changed. Status must be one of
    ALLOWED_STATUSES. Returns 404 if the inspection does not exist and 422
    for an invalid status.
    """
    inspection = get_inspection_or_404(db, inspection_id)

    if (
        request.status is not None
        and request.status not in ALLOWED_STATUSES
    ):
        raise HTTPException(
            status_code=422,
            detail="Invalid inspection status"
        )

    inspection = crud.update_inspection(
        db,
        inspection,
        camera_name=request.camera_name,
        notes=request.notes,
        status=request.status
    )

    return {
        "message": "Inspection updated successfully",
        "inspection_id": inspection.id,
        "camera_name": inspection.camera_name,
        "notes": inspection.notes,
        "status": inspection.status
    }


# =====================================
# 6. PATCH /detections/{id}
# CORRECT DETECTION
# =====================================

@router.patch(
    "/detections/{detection_id}",
    response_model=DetectionUpdateOut
)
def update_detection(
    detection_id: int,
    request: UpdateDetectionRequest,
    db: Session = Depends(get_db)
):
    """
    Correct the class of a detection (for example "car" -> "truck").

    Marks the detection as source="human" so reanalysis will not remove it,
    then recalculates the parent inspection's people count and status.
    Returns 404 if the detection does not exist.
    """
    detection = crud.get_detection(db, detection_id)

    if not detection:
        raise HTTPException(
            status_code=404,
            detail="Detection not found"
        )

    detection = crud.correct_detection(
        db,
        detection,
        request.class_name
    )

    return {
        "message": "Detection corrected successfully",
        "detection_id": detection.id,
        "class_name": detection.class_name,
        "source": detection.source
    }


# =====================================
# 7. DELETE /detections/{id}
# DELETE FALSE POSITIVE
# =====================================

@router.delete(
    "/detections/{detection_id}",
    status_code=204
)
def delete_detection(
    detection_id: int,
    db: Session = Depends(get_db)
):
    """
    Delete a wrong detection (false positive).

    Then recalculates the parent inspection's people count and status.
    Returns 204 with no body, or 404 if the detection does not exist.
    """
    detection = crud.get_detection(db, detection_id)

    if not detection:
        raise HTTPException(
            status_code=404,
            detail="Detection not found"
        )

    crud.delete_detection(db, detection)

    return None


# =====================================
# 8. POST /inspections/{id}/reanalyze
# RUN YOLO AGAIN
# =====================================

@router.post(
    "/inspections/{inspection_id}/reanalyze",
    response_model=ReanalyzeOut
)
def reanalyze_inspection(
    inspection_id: int,
    conf: float = DEFAULT_CONFIDENCE,
    db: Session = Depends(get_db)
):
    """
    Run YOLO again on a stored image, optionally with a new confidence threshold.

    Replaces only the model-generated detections; detections corrected by a
    person (source="human") are kept. Updates the threshold, model name and
    inference time, recalculates people count and status, and returns the
    final list of detections.

    Errors: 404 if the inspection or image file is missing, 422 for an
    invalid confidence, 500 if detection or the database update fails.
    """
    inspection = get_inspection_or_404(db, inspection_id)

    validate_confidence(conf)

    image_path = UPLOAD_DIR / inspection.filename

    if not image_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Image file not found"
        )

    try:
        result, inference_ms = timed_detection(image_path, conf)

        final_detections = crud.replace_model_detections(
            db,
            inspection,
            conf=conf,
            result=result,
            inference_ms=inference_ms
        )

        return {
            "message": "Inspection reanalyzed successfully",
            "inspection_id": inspection.id,
            "confidence": inspection.conf_threshold,
            "people_count": inspection.people_count,
            "status": inspection.status,
            "inference_ms": inspection.inference_ms,
            "detections": final_detections
        }

    except Exception as e:
        db.rollback()

        logger.exception("Reanalysis failed")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# =====================================
# 9. DELETE /inspections/{id}
# DELETE INSPECTION AND IMAGE
# =====================================

@router.delete(
    "/inspections/{inspection_id}",
    status_code=204
)
def delete_inspection(
    inspection_id: int,
    db: Session = Depends(get_db)
):
    """
    Delete an inspection, its detections and its image files.

    Detections are removed by the database cascade. The original image and
    any annotated copy are deleted from uploads/ after the commit succeeds.
    Returns 204 with no body, or 404 if the inspection does not exist.
    """
    inspection = get_inspection_or_404(db, inspection_id)

    image_path = UPLOAD_DIR / inspection.filename

    annotated_path = (
        UPLOAD_DIR /
        f"{image_path.stem}_annotated.jpg"
    )

    crud.delete_inspection(db, inspection)

    # Delete files only after the database delete has succeeded
    if image_path.exists():
        image_path.unlink()

    if annotated_path.exists():
        annotated_path.unlink()

    return None


# =====================================
# 10. GET /stats
# INSPECTION STATISTICS
# =====================================

@router.get("/stats", response_model=StatsOut)
def get_stats(
    db: Session = Depends(get_db)
):
    """
    Overall statistics across all inspections.

    Returns the total number of inspections, how many need review, the
    number of detections per class and the average detection confidence
    (0 if there are no detections). Returns 500 if a query fails.
    """
    try:
        return crud.get_stats(db)

    except Exception as e:
        logger.exception("Stats API failed")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
