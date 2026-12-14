"""
Request and response schemas (Pydantic models) for the API.

FastAPI uses the request models to validate incoming JSON, and the
response models to validate and document every response in /docs.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


# =====================================
# REQUEST SCHEMAS
# =====================================

class UpdateInspectionRequest(BaseModel):
    """
    Body for PUT /inspections/{id}.

    Every field is optional; only fields that are sent (not None) are updated.
    `status` must be one of "new", "needs_review" or "reviewed".
    """

    camera_name: str | None = None
    notes: str | None = None
    status: str | None = None


class UpdateDetectionRequest(BaseModel):
    """
    Body for PATCH /detections/{id}.

    `class_name` is the corrected object class, e.g. "person" or "car".
    """

    class_name: str


# =====================================
# RESPONSE SCHEMAS
# =====================================

class DetectionOut(BaseModel):
    """One stored detection, as returned inside an inspection."""

    # Allows building the schema directly from a SQLAlchemy Detection object
    model_config = ConfigDict(from_attributes=True)

    id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    source: str


class InspectionOut(BaseModel):
    """One inspection without its detections (used in the list endpoint)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    camera_name: str | None
    status: str
    notes: str | None
    people_count: int
    conf_threshold: float
    model_name: str | None
    inference_ms: float | None
    created_at: datetime | None
    updated_at: datetime | None


class InspectionDetailOut(InspectionOut):
    """One inspection together with all of its detections."""

    detections: list[DetectionOut]


class InspectionListOut(BaseModel):
    """Response for GET /inspections: total match count plus one page of results."""

    total_records: int
    limit: int
    offset: int
    inspections: list[InspectionOut]


class InspectionCreateOut(BaseModel):
    """Response for POST /inspections."""

    message: str
    inspection_id: int
    filename: str
    camera_name: str | None
    status: str
    people_count: int
    conf_threshold: float
    model_name: str | None
    inference_ms: float | None
    total_detections: int


class InspectionUpdateOut(BaseModel):
    """Response for PUT /inspections/{id}."""

    message: str
    inspection_id: int
    camera_name: str | None
    notes: str | None
    status: str


class DetectionUpdateOut(BaseModel):
    """Response for PATCH /detections/{id}."""

    message: str
    detection_id: int
    class_name: str
    source: str


class ReanalyzeDetectionOut(BaseModel):
    """Short detection summary returned by the reanalyze endpoint."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    class_name: str
    confidence: float
    source: str


class ReanalyzeOut(BaseModel):
    """Response for POST /inspections/{id}/reanalyze."""

    message: str
    inspection_id: int
    confidence: float
    people_count: int
    status: str
    inference_ms: float | None
    detections: list[ReanalyzeDetectionOut]


class StatsOut(BaseModel):
    """Response for GET /stats."""

    total_inspections: int
    needs_review_count: int
    detections_per_class: dict[str, int]
    average_confidence: float


class HealthOut(BaseModel):
    """Response for GET /health."""

    status: str
    model_name: str
    model_loaded: bool
