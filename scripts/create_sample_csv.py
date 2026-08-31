import json
from pathlib import Path
import pandas as pd

schema = json.loads(
    Path("app/models/bio_schema.json").read_text(encoding="utf-8")
)

row = {
    feature["name"]: feature.get("default", 0)
    for feature in schema["features"]
}

pd.DataFrame([row]).to_csv("sample_biosignal_input.csv", index=False)
print("Created sample_biosignal_input.csv")
