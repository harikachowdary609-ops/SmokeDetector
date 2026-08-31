import argparse
import re
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from app.services.image_features import extract_image_features

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def infer_label(path):
    compact = re.sub(r"[^a-z]", "", " ".join(part.lower() for part in path.parts))
    if "notsmoking" in compact or "nonsmoking" in compact or "nonsmoker" in compact:
        return 0
    if "smoking" in compact or "smoker" in compact:
        return 1
    return None

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--output", default="app/models/image_model.joblib")
args = parser.parse_args()

X, y = [], []

for path in Path(args.data).rglob("*"):
    if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
        label = infer_label(path)
        image = cv2.imread(str(path))
        if label is not None and image is not None:
            X.append(extract_image_features(image))
            y.append(label)

if len(X) < 20 or len(set(y)) != 2:
    raise RuntimeError("Insufficient labelled images were found.")

X = np.vstack(X)
y = np.asarray(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

model = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

print(classification_report(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, output)
print("Saved model:", output)
