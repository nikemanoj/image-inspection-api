"""
Entry point of the Image Inspection API.

Creates the database tables if needed, creates the FastAPI app,
registers the inspection routes and exposes the root and health
check endpoints. The YOLO model is loaded once when app.ml.yolo_model
is imported.

Run with:  python -m uvicorn app.main:app --reload
"""

from fastapi import FastAPI

from app.db import models  # noqa: F401  (registers the tables on Base)
from app.db.database import Base, engine
from app.ml.yolo_model import MODEL_NAME, model
from app.routes.inspections import router as inspections_router
from app.schemas.inspection import HealthOut

# Create any missing tables at startup, so starting the service is one command.
# Existing tables and data are left untouched.
Base.metadata.create_all(bind=engine)

# Create the FastAPI application (title/description appear in /docs)
app = FastAPI(
    title="Image Inspection API",
    description="API for warehouse image inspection using YOLO",
    version="1.0.0"
)

# Register all /inspections, /detections and /stats endpoints
app.include_router(inspections_router)


@app.get("/")
def home():
    """Root endpoint: returns a simple message to show the API is running."""
    return {
        "message": "Image Inspection API is running"
    }


@app.get("/health", response_model=HealthOut)
def health():
    """
    Health check endpoint.

    Returns the API status, the YOLO model file name and whether the
    model was loaded successfully.
    """
    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_loaded": model is not None
    }
