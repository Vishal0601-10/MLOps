import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler

from paths import atomic_write_json, dataset_dir, run_dir

def train_tabular_model(
    config: Dict[str, Any],
    dataset_path: str,
    experiment_id: Optional[str] = None,
    model_name: Optional[str] = None,
    dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Trains RandomForestClassifier/Regressor on preprocessed train.csv and val.csv.
    Saves artifacts into the run artifacts directory.
    """
    root = Path(dataset_path)
    train_csv = root / "train.csv"
    val_csv = root / "val.csv"
    if not train_csv.exists() or not val_csv.exists():
        # fallback: try dataset_dir(dataset_id)
        if dataset_id:
            root2 = dataset_dir(dataset_id)
            train_csv = root2 / "train.csv"
            val_csv = root2 / "val.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError("Missing train.csv/val.csv. Run DatasetPreprocessor first.")

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    target = config.get("target_column") or config.get("target") or config.get("label_column")
    if not target:
        target = train_df.columns[-1]

    feature_cols = [c for c in train_df.columns if c != target]
    if not feature_cols:
        raise ValueError("No feature columns detected")

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target].copy()
    X_val = val_df[feature_cols].copy()
    y_val = val_df[target].copy()

    # Encode categoricals with LabelEncoder per column.
    label_encoders: dict[str, LabelEncoder] = {}
    for col in feature_cols:
        if X_train[col].dtype == object:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_val[col] = le.transform(X_val[col].astype(str))
            label_encoders[col] = le

    # Scale numeric features.
    numeric_cols = [c for c in feature_cols if X_train[c].dtype != object]
    scaler = StandardScaler()
    if numeric_cols:
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols].values)
        X_val[numeric_cols] = scaler.transform(X_val[numeric_cols].values)

    task = (config.get("task_type") or "").lower()
    is_reg = "regression" in task
    if not task:
        # infer from y dtype
        is_reg = np.issubdtype(y_train.dtype, np.number) and "classification" not in (config.get("task") or "").lower()

    if is_reg:
        model = RandomForestRegressor(
            n_estimators=int(config.get("n_estimators", 200)),
            max_depth=config.get("max_depth", None),
            random_state=42,
            n_jobs=-1,
        )
    else:
        model = RandomForestClassifier(
            n_estimators=int(config.get("n_estimators", 200)),
            max_depth=config.get("max_depth", None),
            random_state=42,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    if is_reg:
        rmse = float(mean_squared_error(y_val, preds, squared=False))
        metrics: Dict[str, Any] = {"rmse": rmse}
    else:
        acc = float(accuracy_score(y_val, preds))
        metrics = {"val_accuracy": acc}

    # Persist artifacts
    if dataset_id and experiment_id:
        out_dir = run_dir(dataset_id, experiment_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, out_dir / "model.pkl")
        atomic_write_json(out_dir / "feature_names.json", feature_cols)
        with open(out_dir / "label_encoders.pkl", "wb") as f:
            pickle.dump(label_encoders, f)
        joblib.dump(scaler, out_dir / "scaler.pkl")
    else:
        joblib.dump(model, "model.pkl")

    return metrics
