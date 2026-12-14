"""
Database models (tables) for the Image Inspection API.

- Inspection: one uploaded image and the summary of its analysis
- Detection:  one object (bounding box) found in an inspection image
"""

from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Text, ForeignKey
)
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.db.database import Base


class Inspection(Base):
    """
    One image inspection: an uploaded image together with its YOLO result.

    Stores the stored filename, camera, review status, people count, the
    confidence threshold and model used, and how long inference took.
    Deleting an inspection also deletes all of its detections.
    """

    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)

    # Name of the saved file in the uploads/ folder (a UUID plus extension)
    filename = Column(String(255), nullable=False)
    camera_name = Column(String(100), nullable=True)

    # Review status: "new", "needs_review" or "reviewed"
    status = Column(String(30), default="new")
    notes = Column(Text, nullable=True)

    # Number of "person" detections, and the confidence threshold used
    people_count = Column(Integer, default=0)
    conf_threshold = Column(Float, default=0.25)

    # Model file used and inference time in milliseconds
    model_name = Column(String(100), nullable=True)
    inference_ms = Column(Float, nullable=True)

    # Timestamps: created_at is set by the database, updated_at on every update
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # All detections for this inspection; removed together with the inspection
    detections = relationship(
        "Detection",
        back_populates="inspection",
        cascade="all, delete-orphan"
    )


class Detection(Base):
    """
    One detected object (bounding box) inside an inspection image.

    Stores the class name, confidence score and box corners (x1, y1) to
    (x2, y2) in pixels. `source` is "model" for YOLO output and "human"
    after a person has corrected the detection.
    """

    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)

    # Parent inspection; the database deletes this row if the inspection is deleted
    inspection_id = Column(
        Integer,
        ForeignKey("inspections.id", ondelete="CASCADE"),
        nullable=False
    )

    # Object class (e.g. "person", "car") and the model's confidence score
    class_name = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)

    # Bounding box: top-left (x1, y1) and bottom-right (x2, y2) in pixels
    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)

    # "model" = produced by YOLO, "human" = corrected by a reviewer
    source = Column(String(20), default="model")

    # The Inspection this detection belongs to
    inspection = relationship(
        "Inspection",
        back_populates="detections"
    )
