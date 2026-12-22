from fastapi.testclient import TestClient

from service.app import SETTINGS, app


def test_health_describes_the_model_in_model_json():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    names = ("version", "placeholder", "note", "confidence")
    expected = {"ready": True, "model": SETTINGS["name"], **{name: SETTINGS[name] for name in names}}
    assert response.json() == expected
