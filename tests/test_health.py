from fastapi.testclient import TestClient

from service.app import app


def test_health_says_this_is_the_placeholder():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["model"] == "yolo11n-coco" and body["version"] == "placeholder-1"
    assert body["placeholder"] is True and "Placeholder" in body["note"]
