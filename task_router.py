import json
import os
from pathlib import Path

import pandas as pd


def detect_task(dataset_path):
    path = Path(dataset_path)
    if not path.exists():
        return "image_classification"

    # Segmentation heuristic: masks directory present.
    if (path / "masks").exists():
        return "image_segmentation"

    # Detection heuristic: YOLO/VOC/COCO clues.
    if (path / "labels").exists() or any(path.rglob("*.xml")):
        return "object_detection"
    for jp in path.rglob("*.json"):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "images" in data and "annotations" in data:
                return "object_detection"
        except Exception:
            continue

    # CSV tasks
    csv_files = list(path.rglob("*.csv"))
    if csv_files:
        df = pd.read_csv(csv_files[0], nrows=200)
        cols = [c.lower() for c in df.columns]
        text_hints = {"text", "sentence", "content", "review", "message", "body"}
        if any(c in text_hints for c in cols):
            return "nlp_text_classification"
        numeric_ratio = len(df.select_dtypes(include=["int64", "float64"]).columns) / max(
            1, len(df.columns)
        )
        if numeric_ratio >= 0.5:
            return "tabular_classification"
        return "nlp_text_classification"

    # Image classification default when class folders found.
    split_dirs = [d for d in path.iterdir() if d.is_dir() and d.name.lower() in {"train", "val", "validation", "test"}]
    if split_dirs:
        return "image_classification"
    class_dirs = [d for d in path.iterdir() if d.is_dir() and d.name.lower() not in {"quarantine", "__macosx"}]
    if len(class_dirs) > 1:
        return "image_classification"

    return "object_detection"
