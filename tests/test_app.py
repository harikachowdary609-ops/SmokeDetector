from app import create_app

def build_app(tmp_path):
    return create_app({
        "TESTING": True,
        "DEMO_MODE": True,
        "MONGODB_URI": "",
        "SQLITE_PATH": str(tmp_path / "test.db"),
        "UPLOAD_FOLDER": str(tmp_path / "uploads"),
        "SECRET_KEY": "test-secret",
    })

def test_health(tmp_path):
    app = build_app(tmp_path)
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"

def test_dashboard(tmp_path):
    app = build_app(tmp_path)
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    assert b"Research Dashboard" in response.data

def test_bio_form(tmp_path):
    app = build_app(tmp_path)
    client = app.test_client()
    predictor = app.extensions["predictor"]
    payload = {
        feature["name"]: feature.get("default", 0)
        for feature in predictor.bio_schema["features"]
    }
    response = client.post("/predict/biosignal", data=payload)
    assert response.status_code == 200

def test_status_api(tmp_path):
    app = build_app(tmp_path)
    client = app.test_client()
    response = client.get("/api/v1/status")
    assert response.status_code == 200
    assert response.get_json()["service"] == "ok"
