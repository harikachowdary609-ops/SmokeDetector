import json
import math
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

from .image_features import extract_image_features

class PredictionService:
    def __init__(self, config):
        self.demo_mode = bool(config.get("DEMO_MODE", True))
        self.image_model_path = Path(config["IMAGE_MODEL_PATH"])
        self.bio_model_path = Path(config["BIO_MODEL_PATH"])
        self.bio_schema_path = Path(config["BIO_SCHEMA_PATH"])

        self.image_model = self._load_model(self.image_model_path)
        self.bio_model = self._load_model(self.bio_model_path)
        self.bio_schema = self._load_schema()

    @staticmethod
    def _load_model(path):
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:
            return None

    def _load_schema(self):
        if self.bio_schema_path.exists():
            try:
                return json.loads(self.bio_schema_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"features": []}

    @staticmethod
    def _probability(model, frame):
        if hasattr(model, "predict_proba"):
            return float(model.predict_proba(frame)[0, 1])

        if hasattr(model, "decision_function"):
            score = float(model.decision_function(frame)[0])
            return 1.0 / (1.0 + math.exp(-score))

        raw = float(np.asarray(model.predict(frame)).reshape(-1)[0])
        return min(max(raw, 0.0), 1.0)

    def predict_image(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError("The uploaded file is not a readable image.")

        features = extract_image_features(image).reshape(1, -1)

        if self.image_model is not None:
            probability = self._probability(self.image_model, features)
            source = "trained-model"
        elif self.demo_mode:
            # UI demonstration fallback. This is not a dissertation result.
            brightness = float(features[0, 48])
            edge_density = float(features[0, 53])
            texture = float(features[0, 54])
            raw = -0.45 + (0.75 * edge_density) + (0.20 * texture) - (0.10 * brightness)
            probability = 1.0 / (1.0 + math.exp(-raw))
            source = "demo-fallback"
        else:
            raise RuntimeError(
                "The image model is not installed. Train the image model or set DEMO_MODE=true."
            )

        prediction = "Smoking" if probability >= 0.5 else "Not Smoking"
        confidence = probability if probability >= 0.5 else 1.0 - probability

        return {
            "prediction": prediction,
            "smoking_probability": round(probability, 4),
            "confidence": round(confidence, 4),
            "model_source": source,
            "disclaimer": "Research prototype output. This is not a clinical diagnosis.",
        }

    def parse_bio_form(self, form):
        record = {}
        for feature in self.bio_schema["features"]:
            name = feature["name"]
            raw = form.get(name, feature.get("default", 0))
            try:
                record[name] = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid value for {feature.get('label', name)}.")
        return record

    def predict_biosignal(self, record):
        frame = pd.DataFrame([record])

        if self.bio_model is not None:
            probability = self._probability(self.bio_model, frame)
            source = "trained-model"
        elif self.demo_mode:
            age = float(record.get("age", 40))
            gamma = float(record.get("gamma_gtp", 30))
            haemoglobin = float(record.get("hemoglobin", 14))
            triglyceride = float(record.get("triglyceride", 120))

            raw = (
                -2.25
                + 0.018 * (age - 40)
                + 0.012 * (gamma - 30)
                + 0.18 * (haemoglobin - 14)
                + 0.002 * (triglyceride - 120)
            )
            probability = 1.0 / (1.0 + math.exp(-raw))
            source = "demo-fallback"
        else:
            raise RuntimeError(
                "The bio-signal model is not installed. Train the model or set DEMO_MODE=true."
            )

        prediction = "Smoking" if probability >= 0.5 else "Not Smoking"
        confidence = probability if probability >= 0.5 else 1.0 - probability

        return {
            "prediction": prediction,
            "smoking_probability": round(probability, 4),
            "confidence": round(confidence, 4),
            "model_source": source,
            "disclaimer": "Research prototype output. This is not a clinical diagnosis.",
        }

    def batch_predict_bio(self, csv_path):
        frame = pd.read_csv(csv_path)
        required = [f["name"] for f in self.bio_schema["features"]]
        missing = [name for name in required if name not in frame.columns]

        if missing:
            raise ValueError("Missing required CSV columns: " + ", ".join(missing))

        outputs = []
        for _, row in frame.iterrows():
            record = {name: float(row[name]) for name in required}
            outputs.append(self.predict_biosignal(record))

        result = frame.copy()
        result["prediction"] = [o["prediction"] for o in outputs]
        result["smoking_probability"] = [o["smoking_probability"] for o in outputs]
        result["confidence"] = [o["confidence"] for o in outputs]
        return result

    def status(self):
        return {
            "image_model_loaded": self.image_model is not None,
            "bio_model_loaded": self.bio_model is not None,
            "demo_mode": self.demo_mode,
        }
