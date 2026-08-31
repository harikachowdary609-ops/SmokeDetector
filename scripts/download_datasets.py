from pathlib import Path
import shutil
import kagglehub

DATASETS = {
    "images": "sujaykapadnis/smoking",
    "biosignals": "sooyoungher/smoking-drinking-dataset",
}

root = Path("datasets")
root.mkdir(exist_ok=True)

for name, slug in DATASETS.items():
    print(f"Downloading {slug}...")
    cached = Path(kagglehub.dataset_download(slug))
    target = root / name
    shutil.copytree(cached, target, dirs_exist_ok=True)
    print(f"{name} -> {target}")
