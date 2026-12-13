
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Text, ForeignKey
)
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.db.database import Base


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, index=True)

    filename = Column(String(255), nullable=False)
    camera_name = Column(String(100), nullable=True)

    status = Column(String(30), default="new")
    notes = Column(Text, nullable=True)

    people_count = Column(Integer, default=0)
    conf_threshold = Column(Float, default=0.25)

    model_name = Column(String(100), nullable=True)
    inference_ms = Column(Float, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    detections = relationship(
        "Detection",
        back_populates="inspection",
        cascade="all, delete-orphan"
    )


class Detection(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True, index=True)

    inspection_id = Column(
        Integer,
        ForeignKey("inspections.id", ondelete="CASCADE"),
        nullable=False
    )

    class_name = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)

    x1 = Column(Float, nullable=False)
    y1 = Column(Float, nullable=False)
    x2 = Column(Float, nullable=False)
    y2 = Column(Float, nullable=False)

    source = Column(String(20), default="model")

    inspection = relationship(
        "Inspection",
        back_populates="detections"
    )
