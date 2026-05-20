import json
from dataclasses import is_dataclass, asdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
UPLOADED_DATASETS_DIR = BASE_DIR / "uploaded_datasets"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
REGISTRY_DIR = BASE_DIR / "registry"
LOGS_DIR = BASE_DIR / "logs"


def dataset_dir(dataset_id: str) -> Path:
    return UPLOADED_DATASETS_DIR / dataset_id / "data"


def dataset_runs_dir(dataset_id: str) -> Path:
    return UPLOADED_DATASETS_DIR / dataset_id / "training_runs"


def dataset_logs_dir(dataset_id: str) -> Path:
    return UPLOADED_DATASETS_DIR / dataset_id / "logs"


def run_dir(dataset_id: str, run_id: str) -> Path:
    return dataset_runs_dir(dataset_id) / run_id


def dataset_manifest_path() -> Path:
    return UPLOADED_DATASETS_DIR / "datasets_manifest.json"


def registry_manifest_path() -> Path:
    return REGISTRY_DIR / "manifest.json"


def production_model_path(task_type: str) -> Path:
    return REGISTRY_DIR / "production" / task_type / "model.h5"


def production_classes_path(task_type: str) -> Path:
    return REGISTRY_DIR / "production" / task_type / "class_names.json"


def ensure_base_dirs() -> None:
    for p in (
        UPLOADED_DATASETS_DIR,
        EXPERIMENTS_DIR,
        REGISTRY_DIR,
        LOGS_DIR,
    ):
        p.mkdir(parents=True, exist_ok=True)


def atomic_write_json(path: Path, data: Any) -> None:
    """
    Atomic JSON write helper.

    Requirement: write-then-rename using:
      tmp = path.with_suffix('.tmp')
      tmp.write_text(json.dumps(data, indent=2))
      tmp.rename(path)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(data):
        data = asdict(data)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if path.exists():
        path.unlink()
    tmp.rename(path)

