
from fastapi import FastAPI

from app.ml.yolo_model import MODEL_NAME, model
from app.routes.inspections import router as inspections_router

app = FastAPI(
    title="Image Inspection API",
    description="API for warehouse image inspection using YOLO",
    version="1.0.0"
)

app.include_router(inspections_router)


@app.get("/")
def home():
    return {
        "message": "Image Inspection API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_loaded": model is not None
    }
