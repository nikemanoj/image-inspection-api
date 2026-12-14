"""
Database access (CRUD) functions.

All SQLAlchemy queries live here, so the route handlers in
app/routes/inspections.py only deal with HTTP: validation, files and
error responses.
"""

from datetime import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import Inspection, Detection
from app.ml.yolo_model import evaluate_status


# =====================================
# INSPECTIONS
# =====================================

def get_inspection(db: Session, inspection_id: int) -> Inspection | None:
    """Return the inspection with this id, or None if it does not exist."""
    return db.query(Inspection).filter(
        Inspection.id == inspection_id
    ).first()


def list_inspections(
    db: Session,
    limit: int,
    offset: int,
    status: str | None = None,
    class_name: str | None = None,
    min_people: int | None = None,
    created_after: datetime | None = None
) -> tuple[int, list[Inspection]]:
    """
    Return inspections matching the filters, newest first, one page at a time.

    Returns:
        tuple (total number of matching records, inspections on this page).
    """
    # Start with all inspections and add a filter for each parameter given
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

    # Join with detections to filter by class; distinct() stops an inspection
    # from appearing once per matching detection
    if class_name:
        query = query.join(
            Detection,
            Detection.inspection_id == Inspection.id
        ).filter(
            Detection.class_name == class_name
        ).distinct()

    # Count all matches before paging, so the client knows the total
    total_records = query.count()

    inspections = (
        query.order_by(Inspection.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return total_records, inspections


def _add_model_detections(db: Session, inspection_id: int, detections: list[dict]):
    """Add one Detection row (source="model") per YOLO detection dict."""
    for item in detections:
        db.add(Detection(
            inspection_id=inspection_id,
            class_name=item["class_name"],
            confidence=item["confidence"],
            x1=item["x1"],
            y1=item["y1"],
            x2=item["x2"],
            y2=item["y2"],
            source="model"
        ))


def create_inspection(
    db: Session,
    filename: str,
    camera_name: str | None,
    conf: float,
    result: dict,
    inference_ms: float
) -> Inspection:
    """
    Save a new inspection and all of its detections in one transaction.

    Args:
        result: the dict returned by run_detection().

    The caller must roll back the session if this raises.
    """
    inspection = Inspection(
        filename=filename,
        camera_name=camera_name,
        status=result["status"],
        people_count=result["people_count"],
        conf_threshold=conf,
        model_name=result["model_name"],
        inference_ms=inference_ms
    )

    db.add(inspection)
    # flush() sends the INSERT so inspection.id is available,
    # without committing yet
    db.flush()

    # Save every detected object, linked to this inspection
    _add_model_detections(db, inspection.id, result["detections"])

    db.commit()
    db.refresh(inspection)

    return inspection


def update_inspection(
    db: Session,
    inspection: Inspection,
    camera_name: str | None = None,
    notes: str | None = None,
    status: str | None = None
) -> Inspection:
    """Update only the fields that are not None, then save."""
    if status is not None:
        inspection.status = status

    if camera_name is not None:
        inspection.camera_name = camera_name

    if notes is not None:
        inspection.notes = notes

    db.commit()
    db.refresh(inspection)

    return inspection


def delete_inspection(db: Session, inspection: Inspection):
    """Delete an inspection; its detections are deleted by the cascade."""
    db.delete(inspection)
    db.commit()


# =====================================
# DETECTIONS
# =====================================

def get_detection(db: Session, detection_id: int) -> Detection | None:
    """Return the detection with this id, or None if it does not exist."""
    return db.query(Detection).filter(
        Detection.id == detection_id
    ).first()


def get_detections(db: Session, inspection_id: int) -> list[Detection]:
    """Return all detections of one inspection, ordered by id."""
    return db.query(Detection).filter(
        Detection.inspection_id == inspection_id
    ).order_by(Detection.id).all()


def refresh_inspection_status(db: Session, inspection: Inspection):
    """
    Recalculate an inspection's people count and status from its detections.

    Called after detections change (corrected, deleted or reanalyzed).
    Uses the same business rule as run_detection() (evaluate_status).
    An inspection already marked "reviewed" by a person keeps that status.
    The caller must commit the session.
    """
    # The session has autoflush off, so write pending changes (new, edited or
    # deleted detections) first; otherwise the query below would not see them
    db.flush()

    detections = get_detections(db, inspection.id)

    people_count, status = evaluate_status(
        item.class_name for item in detections
    )

    inspection.people_count = people_count

    if inspection.status != "reviewed":
        inspection.status = status


def correct_detection(db: Session, detection: Detection, class_name: str) -> Detection:
    """
    Change a detection's class, mark it as human-corrected and update
    the parent inspection's people count and status.
    """
    detection.class_name = class_name
    detection.source = "human"

    inspection = get_inspection(db, detection.inspection_id)

    if inspection:
        refresh_inspection_status(db, inspection)

    db.commit()
    db.refresh(detection)

    return detection


def delete_detection(db: Session, detection: Detection):
    """Delete a detection and update the parent inspection's counts."""
    inspection = get_inspection(db, detection.inspection_id)

    db.delete(detection)

    # Recalculate the counts now that this detection is gone
    if inspection:
        refresh_inspection_status(db, inspection)

    db.commit()


def replace_model_detections(
    db: Session,
    inspection: Inspection,
    conf: float,
    result: dict,
    inference_ms: float
) -> list[Detection]:
    """
    Replace an inspection's model detections with a new YOLO result.

    Human-corrected detections (source="human") are kept. Also stores the
    new threshold, model name and inference time, and recalculates the
    people count and status.

    Returns:
        all detections now stored for the inspection.
    The caller must roll back the session if this raises.
    """
    # Remove only model-generated detections.
    # Keep human-corrected detections.
    db.query(Detection).filter(
        Detection.inspection_id == inspection.id,
        Detection.source == "model"
    ).delete(synchronize_session=False)

    db.flush()

    # Add the new model detections
    _add_model_detections(db, inspection.id, result["detections"])

    inspection.conf_threshold = conf
    inspection.model_name = result["model_name"]
    inspection.inference_ms = inference_ms

    refresh_inspection_status(db, inspection)

    db.commit()
    db.refresh(inspection)

    # Return all detections now stored: new model ones plus human corrections
    return get_detections(db, inspection.id)


# =====================================
# STATISTICS
# =====================================

def get_stats(db: Session) -> dict:
    """
    Return overall statistics: total inspections, number needing review,
    detections per class and average detection confidence (0 if none).
    """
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
