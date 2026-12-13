from pydantic import BaseModel


class UpdateInspectionRequest(BaseModel):
    camera_name: str | None = None
    notes: str | None = None
    status: str | None = None


class UpdateDetectionRequest(BaseModel):
    class_name: str