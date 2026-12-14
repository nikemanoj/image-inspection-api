"""
API tests for the Image Inspection API.

Uses FastAPI's TestClient to call the real endpoints. The tests need the
database in .env and the sample image data/samples/bus.jpg.

Run with:  pytest tests/
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

# Client that sends requests straight to the app, without starting a server
client = TestClient(app)

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = BASE_DIR / "data" / "samples" / "bus.jpg"


@pytest.fixture
def inspection_id():
    """
    Create a test inspection from bus.jpg and return its id.

    The test runs at the `yield`; afterwards the inspection is deleted
    so the database is left clean.
    """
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
    """GET /health returns 200, status "healthy" and a loaded model."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_create_inspection(inspection_id):
    """
    Uploading bus.jpg stores the right analysis.

    bus.jpg has 4 people and a bus, so it is expected to be "needs_review"
    (person + vehicle rule), with an inference time recorded.
    """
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
    """GET /inspections returns the paginated list format."""
    response = client.get("/inspections")

    assert response.status_code == 200

    data = response.json()

    assert "total_records" in data
    assert "inspections" in data
    assert isinstance(data["inspections"], list)


def test_get_inspection_by_id(inspection_id):
    """GET /inspections/{id} returns the inspection with its detections list."""
    response = client.get(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == inspection_id
    assert "detections" in data
    assert isinstance(data["detections"], list)


def test_get_inspection_not_found():
    """GET /inspections/{id} returns 404 for an id that does not exist."""
    response = client.get("/inspections/999999")

    assert response.status_code == 404


def test_filter_inspections_by_status(inspection_id):
    """Filtering by status=needs_review returns only inspections with that status."""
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
    """PUT /inspections/{id} saves camera name, notes and status."""
    response = client.put(
        f"/inspections/{inspection_id}",
        json={
            "camera_name": "Updated-Camera",
            "notes": "Automated test completed",
            "status": "reviewed"
        }
    )

    assert response.status_code == 200

    # Read the inspection back to confirm the changes were saved
    response = client.get(
        f"/inspections/{inspection_id}"
    )

    data = response.json()

    assert data["camera_name"] == "Updated-Camera"
    assert data["notes"] == "Automated test completed"
    assert data["status"] == "reviewed"


def test_delete_inspection(inspection_id):
    """DELETE /inspections/{id} returns 204, and the inspection is gone afterwards."""
    response = client.delete(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 204

    response = client.get(
        f"/inspections/{inspection_id}"
    )

    assert response.status_code == 404


def test_reanalyze_keeps_counts(inspection_id):
    """
    Reanalyzing recounts people from the new model detections.

    bus.jpg at conf 0.25 has 4 people and a bus, so the result must still be
    4 people and "needs_review", with only model detections stored.
    """
    response = client.post(
        f"/inspections/{inspection_id}/reanalyze",
        params={"conf": 0.25}
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["people_count"] == 4
    assert data["status"] == "needs_review"
    assert len(data["detections"]) > 0
    assert all(item["source"] == "model" for item in data["detections"])


def test_correct_and_delete_detection(inspection_id):
    """
    PATCH marks a detection as human-corrected; DELETE removes it, and
    both update the inspection's people count.
    """
    detections = client.get(
        f"/inspections/{inspection_id}"
    ).json()["detections"]

    person_ids = [
        item["id"] for item in detections
        if item["class_name"] == "person"
    ]

    # Correct one person to "car": people count drops from 4 to 3
    response = client.patch(
        f"/detections/{person_ids[0]}",
        json={"class_name": "car"}
    )

    assert response.status_code == 200
    assert response.json()["source"] == "human"
    assert client.get(
        f"/inspections/{inspection_id}"
    ).json()["people_count"] == 3

    # Delete another person: people count drops from 3 to 2
    response = client.delete(f"/detections/{person_ids[1]}")

    assert response.status_code == 204
    assert client.get(
        f"/inspections/{inspection_id}"
    ).json()["people_count"] == 2


def test_invalid_file_format():
    """Uploading a .txt file is rejected (415 or 422)."""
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
    """Uploading a .jpg whose content is not a real image is rejected (415 or 422)."""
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
