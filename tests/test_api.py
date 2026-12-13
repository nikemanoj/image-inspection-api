
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = BASE_DIR / "data" / "samples" / "bus.jpg"


@pytest.fixture
def inspection_id():
    with open(SAMPLE_IMAGE, "rb") as image:
        response = client.post(
            "/inspections",
            files={
                "file": ("bus.jpg", image, "image/jpeg")
            },
            data={
                "camera_name": "Test-Camera",
                "conf": 0.25
            }
        )

    assert response.status_code == 201, response.text

    created_id = response.json()["inspection_id"]

    yield created_id

    # Clean up test record
    client.delete(f"/inspections/{created_id}")


def test_health_api():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_create_inspection(inspection_id):
    response = client.get(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == inspection_id
    assert data["people_count"] == 4
    assert data["status"] == "needs_review"
    assert data["inference_ms"] is not None
    assert data["inference_ms"] > 0


def test_get_inspections():
    response = client.get("/inspections")

    assert response.status_code == 200

    data = response.json()

    assert "total_records" in data
    assert "inspections" in data
    assert isinstance(data["inspections"], list)


def test_get_inspection_by_id(inspection_id):
    response = client.get(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == inspection_id
    assert "detections" in data
    assert isinstance(data["detections"], list)


def test_get_inspection_not_found():
    response = client.get("/inspections/999999")

    assert response.status_code == 404


def test_filter_inspections_by_status(inspection_id):
    response = client.get(
        "/inspections",
        params={"status": "needs_review"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_records"] >= 1

    for inspection in data["inspections"]:
        assert inspection["status"] == "needs_review"


def test_update_inspection(inspection_id):
    response = client.put(
        f"/inspections/{inspection_id}",
        json={
            "camera_name": "Updated-Camera",
            "notes": "Automated test completed",
            "status": "reviewed"
        }
    )

    assert response.status_code == 200

    response = client.get(
        f"/inspections/{inspection_id}"
    )

    data = response.json()

    assert data["camera_name"] == "Updated-Camera"
    assert data["notes"] == "Automated test completed"
    assert data["status"] == "reviewed"


def test_delete_inspection(inspection_id):
    response = client.delete(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 204

    response = client.get(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 404


def test_invalid_file_format():
    response = client.post(
        "/inspections",
        files={
            "file": (
                "invalid.txt",
                b"This is not an image",
                "text/plain"
            )
        }
    )

    assert response.status_code in (415, 422)


def test_corrupted_image():
    response = client.post(
        "/inspections",
        files={
            "file": (
                "corrupted.jpg",
                b"Invalid image content",
                "image/jpeg"
            )
        }
    )

    assert response.status_code in (415, 422)
