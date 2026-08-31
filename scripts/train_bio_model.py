import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def canonical(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

parser = argparse.ArgumentParser()
parser.add_argument("--csv", required=True)
parser.add_argument("--output", default="app/models/bio_model.joblib")
parser.add_argument("--schema", default="app/models/bio_schema.json")
args = parser.parse_args()

frame = pd.read_csv(args.csv)

target = None
for column in frame.columns:
    if canonical(column) in {"smoking", "smoker", "smokingstatus"}:
        target = column
        break

if target is None:
    matches = [c for c in frame.columns if "smok" in canonical(c)]
    if matches:
        target = matches[0]

if target is None:
    raise RuntimeError("Smoking target column was not found.")

target_series = frame[target]

if pd.api.types.is_numeric_dtype(target_series):
    values = sorted(target_series.dropna().unique())
    if len(values) != 2:
        raise RuntimeError("The target is not binary.")
    y = target_series.map({values[0]: 0, values[-1]: 1})
else:
    normalized = target_series.astype(str).str.strip().str.lower()
    y = normalized.map(
        lambda value: 1
        if value in {"1", "yes", "y", "true", "smoker", "smoking"}
        else 0
    )

X = frame.drop(columns=[target], errors="ignore")

identifier_columns = [
    c for c in X.columns
    if canonical(c) in {"id", "index", "unnamed0", "patientid", "personid"}
]
X = X.drop(columns=identifier_columns, errors="ignore")

numeric = X.select_dtypes(include="number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        numeric,
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]),
        categorical,
    ),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    ),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

pipeline.fit(X_train, y_train)

probabilities = pipeline.predict_proba(X_test)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

print(classification_report(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, output)

schema = {
    "features": [
        {
            "name": column,
            "label": column.replace("_", " ").title(),
            "default": 0,
        }
        for column in numeric
    ]
}
Path(args.schema).write_text(json.dumps(schema, indent=2), encoding="utf-8")

print("Saved model:", output)
print("Saved schema:", args.schema)
