"""FastAPI inference and experiment API for AutoVision."""

import io
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import tensorflow as tf
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from PIL import Image

from dataset_uploader import get_uploader
from experiment_tracker import get_tracker
from logger import get_logger
from paths import production_classes_path, production_model_path, REGISTRY_DIR

logger = get_logger("api")
tracker = get_tracker()
uploader = get_uploader()
START_TS = time.time()


class NLPInput(BaseModel):
    text: str


def _read_classes(path: Path) -> list:
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data.get("class_names", [])
            if isinstance(data, list):
                return data
    except Exception as e:
        logger.error(f"Failed to read class names from {path}: {e}")
    return []


def _load_production_image_model() -> tuple[Optional[Any], list]:
    """Load the production image classification model at startup."""
    model_path = production_model_path("image_classification")
    class_path = production_classes_path("image_classification")
    if not model_path.exists():
        return None, []
    try:
        model = tf.keras.models.load_model(str(model_path))
        classes = _read_classes(class_path)
        return model, classes
    except Exception as e:
        logger.error(f"Failed to load production image model: {e}")
        return None, []


def _load_production_tabular_model() -> tuple[Optional[Any], list, dict]:
    """Load the production tabular classification model at startup."""
    model_path = REGISTRY_DIR / "production" / "tabular_classification" / "model.pkl"
    feature_names_path = REGISTRY_DIR / "production" / "tabular_classification" / "feature_names.json"
    label_encoders_path = REGISTRY_DIR / "production" / "tabular_classification" / "label_encoders.pkl"
    
    if not model_path.exists():
        return None, [], {}
    try:
        model = joblib.load(str(model_path))
        feature_names = json.loads(feature_names_path.read_text()) if feature_names_path.exists() else []
        label_encoders = joblib.load(str(label_encoders_path)) if label_encoders_path.exists() else {}
        return model, feature_names, label_encoders
    except Exception as e:
        logger.error(f"Failed to load production tabular model: {e}")
        return None, [], {}


def _load_production_nlp_model():
    """Load the production NLP classification model at startup."""
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        logger.warning("transformers module not installed - NLP inference disabled")
        return None, None
    
    model_dir = REGISTRY_DIR / "production" / "nlp_classification" / "nlp_model"
    if not model_dir.exists():
        return None, None
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        return tokenizer, model
    except Exception as e:
        logger.error(f"Failed to load production NLP model: {e}")
        return None, None


def _top3(pred: np.ndarray, class_names: list) -> list:
    idx = np.argsort(pred)[::-1][:3]
    out = []
    for i in idx:
        label = class_names[i] if i < len(class_names) else str(i)
        out.append({"class": label, "probability": float(pred[i])})
    return out


@asynccontextmanager
async def _lifespan(app_obj: FastAPI):
    # Load all production models at startup
    image_model, image_classes = _load_production_image_model()
    tabular_model, tabular_features, tabular_encoders = _load_production_tabular_model()
    nlp_tokenizer, nlp_model = _load_production_nlp_model()
    
    app_obj.state.image_model = image_model
    app_obj.state.image_class_names = image_classes
    app_obj.state.tabular_model = tabular_model
    app_obj.state.tabular_features = tabular_features
    app_obj.state.tabular_encoders = tabular_encoders
    app_obj.state.nlp_tokenizer = nlp_tokenizer
    app_obj.state.nlp_model = nlp_model
    yield


app = FastAPI(title="AutoVision MLOps API", version="2.0.0", lifespan=_lifespan)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "image_model_loaded": bool(getattr(app.state, "image_model", None)),
        "uptime_seconds": int(time.time() - START_TS),
    }


@app.get("/datasets")
def datasets() -> list[Dict[str, Any]]:
    items = []
    for dataset_id, info in (uploader.list_datasets() or {}).items():
        best = tracker.get_best_run(dataset_id)
        items.append(
            {
                "dataset_id": dataset_id,
                "name": info.get("name"),
                "task_type": info.get("task_type"),
                "has_production": best is not None,
                "best_accuracy": (best or {}).get("best_val_accuracy", 0.0),
            }
        )
    return items


@app.post("/predict_image")
async def predict_image(dataset_id: Optional[str] = None, file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=422, detail="Invalid file type; expected image/*")
        if dataset_id:
            # Production serving is keyed by task type, not dataset_id.
            # Dataset-scoped serving can be added by preloading models during startup.
            raise HTTPException(status_code=400, detail="dataset_id is not supported for serving in this build")

        model = getattr(app.state, "image_model", None)
        classes = getattr(app.state, "image_class_names", [])
        if model is None:
            raise HTTPException(status_code=503, detail="No production image model loaded")

        image = Image.open(io.BytesIO(await file.read())).convert("RGB").resize((224, 224))
        arr = np.expand_dims(np.array(image) / 255.0, axis=0)
        pred = model.predict(arr, verbose=0)[0]
        top3 = _top3(pred, classes)
        return {"predicted_class": top3[0]["class"], "confidence": top3[0]["probability"], "top3": top3}
    except Exception as e:
        logger.error(f"predict_image failed: {e}")
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict_tabular")
async def predict_tabular(payload: Dict[str, Any], dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        model = getattr(app.state, "tabular_model", None)
        feature_names = getattr(app.state, "tabular_features", [])
        label_encoders = getattr(app.state, "tabular_encoders", {})
        
        if model is None:
            raise HTTPException(status_code=503, detail="No production tabular model loaded")
        
        # Prepare features in the correct order
        features = [payload.get(fname, 0) for fname in feature_names]
        
        # Apply label encoding for categorical features
        for i, fname in enumerate(feature_names):
            if fname in label_encoders:
                encoder = label_encoders[fname]
                try:
                    features[i] = encoder.transform([features[i]])[0]
                except Exception:
                    features[i] = 0
        
        pred_arr = np.array([features])
        pred = model.predict(pred_arr)[0]
        class_names = model.classes_ if hasattr(model, 'classes_') else [str(i) for i in range(len(pred) if hasattr(pred, '__len__') else 1)]
        
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(pred_arr)[0]
            probabilities = {str(class_names[i]): float(proba[i]) for i in range(len(class_names))}
        else:
            probabilities = {str(class_names[int(pred)]): 1.0}
        
        return {
            "prediction": str(class_names[int(pred)] if isinstance(pred, (int, np.integer)) else pred),
            "probabilities": probabilities,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"predict_tabular failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/predict_nlp")
async def predict_nlp(payload: NLPInput, dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        tokenizer = getattr(app.state, "nlp_tokenizer", None)
        model = getattr(app.state, "nlp_model", None)
        
        if tokenizer is None or model is None:
            raise HTTPException(status_code=503, detail="No production NLP model loaded")
        
        # Tokenize input
        try:
            import torch
        except ImportError:
            raise HTTPException(status_code=503, detail="torch not installed - NLP inference unavailable")
        
        inputs = tokenizer(payload.text, return_tensors="pt", truncation=True, max_length=512)
        
        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
        
        logits = outputs.logits.numpy()[0]
        pred_idx = int(np.argmax(logits))
        confidence = float(np.max(np.exp(logits) / np.sum(np.exp(logits))))
        
        # Load class names if available
        label_file = REGISTRY_DIR / "production" / "nlp_classification" / "class_names.json"
        if label_file.exists():
            labels = json.loads(label_file.read_text()).get("class_names", [])
            pred_label = labels[pred_idx] if pred_idx < len(labels) else f"class_{pred_idx}"
        else:
            pred_label = f"class_{pred_idx}"
        
        return {
            "prediction": pred_label,
            "confidence": confidence,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"predict_nlp failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/experiments/{dataset_id}")
def experiments_by_dataset(dataset_id: str) -> Dict[str, Any]:
    return {"runs": tracker.get_runs_for_dataset(dataset_id)}


@app.get("/runs/{dataset_id}/{run_id}")
def run_detail(dataset_id: str, run_id: str) -> Dict[str, Any]:
    detail = tracker.get_run_detail(dataset_id, run_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Run not found")
    return detail
