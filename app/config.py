import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

def env_bool(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}

class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "development-only-change-me")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024

    UPLOAD_FOLDER = str(BASE_DIR / "uploads")
    SQLITE_PATH = str(BASE_DIR / "data" / "predictions.db")

    MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
    MONGODB_DB = os.getenv("MONGODB_DB", "smoker_detection")

    DEMO_MODE = env_bool("DEMO_MODE", True)

    IMAGE_MODEL_PATH = os.getenv(
        "IMAGE_MODEL_PATH",
        str(BASE_DIR / "app" / "models" / "image_model.joblib"),
    )
    BIO_MODEL_PATH = os.getenv(
        "BIO_MODEL_PATH",
        str(BASE_DIR / "app" / "models" / "bio_model.joblib"),
    )
    BIO_SCHEMA_PATH = os.getenv(
        "BIO_SCHEMA_PATH",
        str(BASE_DIR / "app" / "models" / "bio_schema.json"),
    )

    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
    ALLOWED_CSV_EXTENSIONS = {"csv"}
