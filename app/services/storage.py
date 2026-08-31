import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

try:
    from pymongo import MongoClient, DESCENDING
except Exception:
    MongoClient = None
    DESCENDING = -1

class StorageService:
    def __init__(self, config):
        self.backend = "sqlite"
        self.sqlite_path = Path(config["SQLITE_PATH"])
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.mongo_collection = None

        uri = config.get("MONGODB_URI", "")
        if uri and MongoClient is not None:
            try:
                client = MongoClient(uri, serverSelectionTimeoutMS=3000)
                client.admin.command("ping")
                database = client[config.get("MONGODB_DB", "smoker_detection")]
                self.mongo_collection = database["prediction_history"]
                self.mongo_collection.create_index("created_at")
                self.backend = "mongodb"
            except Exception:
                self.mongo_collection = None

        if self.mongo_collection is None:
            self._init_sqlite()

    def _connect(self):
        connection = sqlite3.connect(self.sqlite_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_sqlite(self):
        with self._connect() as connection:
            connection.execute(
                '''
                CREATE TABLE IF NOT EXISTS predictions(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_type TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    probability REAL NOT NULL,
                    confidence REAL NOT NULL,
                    model_source TEXT NOT NULL,
                    input_summary TEXT,
                    created_at TEXT NOT NULL
                )
                '''
            )

    def save(self, prediction_type, result, summary):
        created_at = datetime.now(timezone.utc).isoformat()
        document = {
            "prediction_type": prediction_type,
            "prediction": result["prediction"],
            "probability": result["smoking_probability"],
            "confidence": result["confidence"],
            "model_source": result["model_source"],
            "input_summary": summary,
            "created_at": created_at,
        }

        if self.mongo_collection is not None:
            self.mongo_collection.insert_one(document)
        else:
            with self._connect() as connection:
                connection.execute(
                    '''
                    INSERT INTO predictions
                    (prediction_type, prediction, probability, confidence,
                     model_source, input_summary, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (
                        document["prediction_type"],
                        document["prediction"],
                        document["probability"],
                        document["confidence"],
                        document["model_source"],
                        json.dumps(summary),
                        created_at,
                    ),
                )
        return document

    def recent(self, limit=100):
        if self.mongo_collection is not None:
            rows = list(
                self.mongo_collection
                .find({}, {"_id": 0})
                .sort("created_at", DESCENDING)
                .limit(limit)
            )
            for row in rows:
                row["smoking_probability"] = row.pop("probability", 0)
            return rows

        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        output = []
        for row in rows:
            item = dict(row)
            item["smoking_probability"] = item.pop("probability")
            output.append(item)
        return output

    def stats(self):
        rows = self.recent(2000)
        total = len(rows)
        smoking = sum(1 for row in rows if row.get("prediction") == "Smoking")
        image_count = sum(1 for row in rows if row.get("prediction_type") == "image")
        bio_count = sum(1 for row in rows if row.get("prediction_type") == "biosignal")

        return {
            "total": total,
            "smoking": smoking,
            "not_smoking": total - smoking,
            "image_count": image_count,
            "bio_count": bio_count,
            "smoking_rate": round((smoking / total) * 100, 1) if total else 0,
            "backend": self.backend,
        }
