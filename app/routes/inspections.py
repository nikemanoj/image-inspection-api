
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
    Depends,
    HTTPException
)
from fastapi.responses import FileResponse
#from pydantic import BaseModel
from app.schemas.inspection import (
    UpdateInspectionRequest,
    UpdateDetectionRequest
)
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.database import SessionLocal
from app.db.models import Inspection, Detection

from app.ml.yolo_model import (
    run_detection,
    model,
    DEFAULT_CONFIDENCE,
    DEFAULT_IOU,
    MAX_PEOPLE,
    VEHICLE_CLASSES
)


router = APIRouter()
logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"]

ALLOWED_STATUSES = ["new", "needs_review", "reviewed"]




# =====================================
# DATABASE DEPENDENCY
# =====================================

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# =====================================
# HELPER: UPDATE INSPECTION STATUS
# =====================================

def update_inspection_status(db: Session, inspection: Inspection):

    detections = db.query(Detection).filter(
        Detection.inspection_id == inspection.id
    ).all()

    people_count = sum(
        1 for item in detections
        if item.class_name == "person"
    )

    vehicle_detected = any(
        item.class_name in VEHICLE_CLASSES
        for item in detections
    )

    person_detected = people_count > 0

    needs_review = (
        people_count > MAX_PEOPLE
        or (person_detected and vehicle_detected)
    )

    inspection.people_count = people_count

    if inspection.status != "reviewed":
        inspection.status = (
            "needs_review" if needs_review else "new"
        )


# =====================================
# 1. POST /inspections
# UPLOAD IMAGE AND RUN YOLO
# =====================================

@router.post("/inspections", status_code=201)
async def create_inspection(
    file: UploadFile = File(...),
    camera_name: str | None = Form(None),
    conf: float = Form(DEFAULT_CONFIDENCE),
    db: Session = Depends(get_db)
):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    if not 0 < conf <= 1:
        raise HTTPException(
            status_code=422,
            detail="Confidence must be between 0 and 1"
        )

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

    try:
        Image.open(BytesIO(contents)).verify()
    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Invalid or corrupted image"
        )

    unique_filename = f"{uuid.uuid4()}{extension}"
    image_path = UPLOAD_DIR / unique_filename

    try:
        with open(image_path, "wb") as image_file:
            image_file.write(contents)

        start_time = time.perf_counter()

        result = run_detection(
            str(image_path),
            confidence=conf
        )

        inference_ms = (
            time.perf_counter() - start_time
        ) * 1000

        inspection = Inspection(
            filename=unique_filename,
            camera_name=camera_name,
            status=result["status"],
            people_count=result["people_count"],
            conf_threshold=conf,
            model_name=result["model_name"],
            inference_ms=inference_ms
        )

        db.add(inspection)
        db.flush()

        for item in result["detections"]:
            detection = Detection(
                inspection_id=inspection.id,
                class_name=item["class_name"],
                confidence=item["confidence"],
                x1=item["x1"],
                y1=item["y1"],
                x2=item["x2"],
                y2=item["y2"],
                source="model"
            )
            db.add(detection)

        db.commit()
        db.refresh(inspection)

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


from datetime import datetime

@router.get("/inspections")
def get_inspections(
    limit: int = 10,
    offset: int = 0,
    status: str | None = None,
    class_name: str | None = None,
    min_people: int | None = None,
    created_after: datetime | None = None,
    db: Session = Depends(get_db)
):
    query = db.query(Inspection)

    if status:
        query = query.filter(Inspection.status == status)

    if min_people is not None:
        query = query.filter(
            Inspection.people_count >= min_people
        )

    if created_after:
        query = query.filter(
            Inspection.created_at >= created_after
        )

    if class_name:
        query = query.join(
            Detection,
            Detection.inspection_id == Inspection.id
        ).filter(
            Detection.class_name == class_name
        ).distinct()

    total_records = query.count()

    inspections = (
        query.order_by(Inspection.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return {
        "total_records": total_records,
        "limit": limit,
        "offset": offset,
        "inspections": [
            {
                "id": item.id,
                "filename": item.filename,
                "camera_name": item.camera_name,
                "status": item.status,
                "notes": item.notes,
                "people_count": item.people_count,
                "conf_threshold": item.conf_threshold,
                "model_name": item.model_name,
                "inference_ms": item.inference_ms,
                "created_at": item.created_at,
                "updated_at": item.updated_at
            }
            for item in inspections
        ]
    }



# =====================================
# 3. GET /inspections/{id}
# GET SINGLE INSPECTION
# =====================================

@router.get("/inspections/{inspection_id}")
def get_inspection(
    inspection_id: int,
    db: Session = Depends(get_db)
):

    inspection = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if not inspection:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found"
        )

    detections = db.query(Detection).filter(
        Detection.inspection_id == inspection_id
    ).all()

    return {
        "id": inspection.id,
        "filename": inspection.filename,
        "camera_name": inspection.camera_name,
        "status": inspection.status,
        "notes": inspection.notes,
        "people_count": inspection.people_count,
        "conf_threshold": inspection.conf_threshold,
        "model_name": inspection.model_name,
        "inference_ms": inspection.inference_ms,
        "created_at": inspection.created_at,
        "updated_at": inspection.updated_at,
        "detections": [
            {
                "id": item.id,
                "class_name": item.class_name,
                "confidence": item.confidence,
                "x1": item.x1,
                "y1": item.y1,
                "x2": item.x2,
                "y2": item.y2,
                "source": item.source
            }
            for item in detections
        ]
    }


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

    inspection = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if not inspection:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found"
        )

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

@router.put("/inspections/{inspection_id}")
def update_inspection(
    inspection_id: int,
    request: UpdateInspectionRequest,
    db: Session = Depends(get_db)
):

    inspection = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if not inspection:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found"
        )

    if request.status is not None:
        if request.status not in ALLOWED_STATUSES:
            raise HTTPException(
                status_code=422,
                detail="Invalid inspection status"
            )

        inspection.status = request.status

    if request.camera_name is not None:
        inspection.camera_name = request.camera_name

    if request.notes is not None:
        inspection.notes = request.notes

    db.commit()
    db.refresh(inspection)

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

@router.patch("/detections/{detection_id}")
def update_detection(
    detection_id: int,
    request: UpdateDetectionRequest,
    db: Session = Depends(get_db)
):

    detection = db.query(Detection).filter(
        Detection.id == detection_id
    ).first()

    if not detection:
        raise HTTPException(
            status_code=404,
            detail="Detection not found"
        )

    detection.class_name = request.class_name
    detection.source = "human"

    inspection = db.query(Inspection).filter(
        Inspection.id == detection.inspection_id
    ).first()

    if inspection:
        update_inspection_status(db, inspection)

    db.commit()
    db.refresh(detection)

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

    detection = db.query(Detection).filter(
        Detection.id == detection_id
    ).first()

    if not detection:
        raise HTTPException(
            status_code=404,
            detail="Detection not found"
        )

    inspection = db.query(Inspection).filter(
        Inspection.id == detection.inspection_id
    ).first()

    db.delete(detection)

    if inspection:
        update_inspection_status(db, inspection)

    db.commit()

    return None


# =====================================
# 8. POST /inspections/{id}/reanalyze
# RUN YOLO AGAIN
# =====================================

@router.post("/inspections/{inspection_id}/reanalyze")
def reanalyze_inspection(
    inspection_id: int,
    conf: float = DEFAULT_CONFIDENCE,
    db: Session = Depends(get_db)
):

    inspection = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if not inspection:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found"
        )

    if not 0 < conf <= 1:
        raise HTTPException(
            status_code=422,
            detail="Confidence must be between 0 and 1"
        )

    image_path = UPLOAD_DIR / inspection.filename

    if not image_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Image file not found"
        )

    try:
        start_time = time.perf_counter()

        result = run_detection(
            str(image_path),
            confidence=conf
        )

        inference_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Remove only model-generated detections.
        # Keep human-corrected detections.

        db.query(Detection).filter(
            Detection.inspection_id == inspection_id,
            Detection.source == "model"
        ).delete(synchronize_session=False)

        db.flush()

        for item in result["detections"]:
            detection = Detection(
                inspection_id=inspection_id,
                class_name=item["class_name"],
                confidence=item["confidence"],
                x1=item["x1"],
                y1=item["y1"],
                x2=item["x2"],
                y2=item["y2"],
                source="model"
            )
            db.add(detection)

        inspection.conf_threshold = conf
        inspection.model_name = result["model_name"]
        inspection.inference_ms = inference_ms

        update_inspection_status(db, inspection)

        db.commit()
        db.refresh(inspection)

        final_detections = db.query(Detection).filter(
            Detection.inspection_id == inspection_id
        ).all()

        return {
            "message": "Inspection reanalyzed successfully",
            "inspection_id": inspection.id,
            "confidence": inspection.conf_threshold,
            "people_count": inspection.people_count,
            "status": inspection.status,
            "inference_ms": inspection.inference_ms,
            "detections": [
                {
                    "id": item.id,
                    "class_name": item.class_name,
                    "confidence": item.confidence,
                    "source": item.source
                }
                for item in final_detections
            ]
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

    inspection = db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()

    if not inspection:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found"
        )

    image_path = UPLOAD_DIR / inspection.filename

    annotated_path = (
        UPLOAD_DIR /
        f"{image_path.stem}_annotated.jpg"
    )

    db.delete(inspection)
    db.commit()

    if image_path.exists():
        image_path.unlink()

    if annotated_path.exists():
        annotated_path.unlink()

    return None


# =====================================
# 10. GET /stats
# INSPECTION STATISTICS
# =====================================

@router.get("/stats")
def get_stats(
    db: Session = Depends(get_db)
):

    try:
        # Total inspections
        total_inspections = (
            db.query(func.count(Inspection.id)).scalar()
            or 0
        )

        # Inspections requiring review
        needs_review_count = (
            db.query(func.count(Inspection.id))
            .filter(Inspection.status == "needs_review")
            .scalar()
            or 0
        )

        # Detections grouped by class
        detection_results = (
            db.query(
                Detection.class_name,
                func.count(Detection.id)
            )
            .group_by(Detection.class_name)
            .all()
        )

        detections_per_class = {
            class_name: count
            for class_name, count in detection_results
        }

        # Average confidence
        average_confidence = (
            db.query(func.avg(Detection.confidence))
            .scalar()
        )

        if average_confidence is None:
            average_confidence = 0
        else:
            average_confidence = round(
                float(average_confidence), 4
            )

        return {
            "total_inspections": total_inspections,
            "needs_review_count": needs_review_count,
            "detections_per_class": detections_per_class,
            "average_confidence": average_confidence
        }

    except Exception as e:
        logger.exception("Stats API failed")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
