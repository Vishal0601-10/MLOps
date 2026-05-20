import json
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from paths import atomic_write_json, dataset_dir, run_dir


def _detect_text_col(df: pd.DataFrame) -> str:
    hints = ["text", "content", "review", "tweet", "comment", "sentence", "body", "message"]
    lower = {c.lower(): c for c in df.columns}
    for h in hints:
        for k, v in lower.items():
            if h in k:
                return v
    obj_cols = [c for c in df.columns if df[c].dtype == object]
    return obj_cols[0] if obj_cols else df.columns[0]


def _detect_label_col(df: pd.DataFrame, config: Dict[str, Any]) -> str:
    priority = [
        "label",
        "target",
        "class",
        "y",
        "output",
        "result",
        "Category",
        "Label",
        "Target",
    ]
    if config.get("label_column"):
        return str(config["label_column"])
    if config.get("target_column"):
        return str(config["target_column"])
    mapping = {c.lower(): c for c in df.columns}
    for p in priority:
        k = p.lower()
        if k in mapping:
            return mapping[k]
    return df.columns[-1]


@dataclass
class _TextDataset(torch.utils.data.Dataset):
    encodings: Dict[str, Any]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def train_nlp_model(
    config: Dict[str, Any],
    dataset_path: str,
    experiment_id: Optional[str] = None,
    model_name: Optional[str] = None,
    dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fine-tune distilbert-base-uncased using HuggingFace Trainer API.
    Saves model into the run artifacts directory.
    """
    root = Path(dataset_path)
    # Lazy-import transformers to avoid failing global pipeline imports in environments
    # where TF/Keras compatibility packages are missing.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    if (not train_csv.exists() or not val_csv.exists()) and dataset_id:
        root2 = dataset_dir(dataset_id)
        train_csv = root2 / "train.csv"
        val_csv = root2 / "val.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError("Missing train.csv/val.csv. Run DatasetPreprocessor first.")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    text_col = _detect_text_col(train_df)
    label_col = _detect_label_col(train_df, config)

    train_texts = train_df[text_col].astype(str).tolist()
    val_texts = val_df[text_col].astype(str).tolist()

    # Encode labels to ids
    labels_raw = sorted(set(train_df[label_col].astype(str).tolist()))
    label_to_id = {l: i for i, l in enumerate(labels_raw)}
    y_train = [label_to_id[str(x)] for x in train_df[label_col].astype(str).tolist()]
    y_val = [label_to_id.get(str(x), 0) for x in val_df[label_col].astype(str).tolist()]

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    enc_train = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    enc_val = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

    train_ds = _TextDataset(enc_train, y_train)
    val_ds = _TextDataset(enc_val, y_val)

    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(label_to_id)
    )

    out_dir = None
    if dataset_id and experiment_id:
        out_dir = run_dir(dataset_id, experiment_id) / "nlp_model"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path("nlp_model")

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=int(config.get("epochs", 3)),
        per_device_train_batch_size=int(config.get("batch_size", 8)),
        per_device_eval_batch_size=int(config.get("batch_size", 8)),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to=[],
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds)}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    val_acc = float(metrics.get("eval_accuracy", 0.0) or 0.0)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    atomic_write_json(out_dir / "label_map.json", {"label_to_id": label_to_id, "id_to_label": labels_raw})
    atomic_write_json(out_dir / "feature_columns.json", {"text_column": text_col, "label_column": label_col})

    return {"val_accuracy": val_acc}
