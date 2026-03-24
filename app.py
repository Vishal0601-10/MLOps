from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import os
from model_registry import get_registry
from experiment_tracker import get_tracker
from logger import get_logger

app = FastAPI(title="AutoVision MLOps API", version="1.0.0")

logger = get_logger()
registry = get_registry()
tracker = get_tracker()

models = {}
class_names_by_task = {}


def load_models():
    """Load production models from the registry into memory."""
    try:
        # Preferred: new registry layout
        prod_dir = os.path.join("registry", "production", "image_classification")
        prod_model_path = os.path.join(prod_dir, "model.h5")
        prod_classes_path = os.path.join(prod_dir, "class_names.json")

        if os.path.exists(prod_model_path):
            models["image_classification"] = tf.keras.models.load_model(prod_model_path)
            # Prefer class names persisted with the production model
            if os.path.exists(prod_classes_path):
                with open(prod_classes_path, "r") as f:
                    class_names_by_task["image_classification"] = json.load(f)
            else:
                dataset_path = "dataset"
                if os.path.exists(dataset_path):
                    class_names_by_task["image_classification"] = sorted(
                        d
                        for d in os.listdir(dataset_path)
                        if os.path.isdir(os.path.join(dataset_path, d))
                    )
            logger.info(f"Loaded image classification model from {prod_model_path}")

        # Fallback to legacy single production model
        elif os.path.exists("registry/production_model.h5"):
            legacy_path = "registry/production_model.h5"
            models["image_classification"] = tf.keras.models.load_model(legacy_path)
            legacy_classes_path = "registry/production_model_classes.json"
            if os.path.exists(legacy_classes_path):
                with open(legacy_classes_path, "r") as f:
                    class_names_by_task["image_classification"] = json.load(f)
            else:
                dataset_path = "dataset"
                if os.path.exists(dataset_path):
                    class_names_by_task["image_classification"] = sorted(
                        d
                        for d in os.listdir(dataset_path)
                        if os.path.isdir(os.path.join(dataset_path, d))
                    )
            logger.info(f"Loaded legacy production model from {legacy_path}")
        else:
            logger.warning("No production image classification model found in registry.")

    except Exception as e:
        logger.error(f"Error loading models: {e}")


load_models()

# ============= Health & Info Endpoints =============

@app.get("/")
def root():
    return {
        "status": "running",
        "service": "AutoVision MLOps API",
        "version": "1.0.0"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "total_experiments": len(tracker.results.get("experiments", []))
    }

@app.get("/info")
def api_info():
    registry_models = registry.list_models()
    return {
        "api_name": "AutoVision MLOps",
        "description": "Autonomous ML Pipeline API",
        "available_endpoints": [
            "/predict_image",
            "/predict_tabular",
            "/predict_text",
            "/experiments",
            "/models",
            "/health"
        ],
        "registered_models": registry_models,
        "summary": tracker.get_summary()
    }

# ============= Experiment Endpoints =============

@app.get("/experiments")
def get_experiments(task_type: str = None, limit: int = 10):
    experiments = tracker.get_experiment_history(task_type=task_type, limit=limit)
    return {"experiments": experiments}

@app.get("/experiments/best")
def get_best_experiment(task_type: str = None):
    best = tracker.get_best_experiment(task_type=task_type)
    if not best:
        raise HTTPException(status_code=404, detail="No experiments found")
    return best

@app.get("/experiments/summary")
def get_experiments_summary():
    return tracker.get_summary()

# ============= Model Management Endpoints =============

@app.get("/models")
def list_models(task_type: str = None):
    models_dict = registry.list_models(task_type=task_type)
    return {"models": models_dict}

@app.get("/models/{task_type}/versions")
def get_model_versions(task_type: str):
    versions = registry.get_model_versions(task_type)
    return {
        "task_type": task_type,
        "versions": versions
    }

@app.get("/models/{task_type}/{version}")
def get_model_details(task_type: str, version: str):
    model_data = registry.get_model(task_type, version)
    if not model_data:
        raise HTTPException(status_code=404, detail="Model not found")
    return model_data

# ============= Image Classification Endpoint =============

@app.post("/predict_image")
async def predict_image(file: UploadFile):
    if "image_classification" not in models:
        raise HTTPException(status_code=503, detail="Image classification model not loaded")
    
    try:
        # Read and preprocess image
        image = Image.open(io.BytesIO(await file.read())).convert('RGB').resize((224, 224))
        img_array = np.expand_dims(np.array(image) / 255.0, axis=0)
        
        # Make prediction
        model = models["image_classification"]
        predictions = model.predict(img_array, verbose=0)
        predicted_index = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        
        class_names = class_names_by_task.get("image_classification", [])
        predicted_label = class_names[predicted_index] if predicted_index < len(class_names) else "Unknown"
        
        return {
            "prediction_index": int(predicted_index),
            "prediction_label": predicted_label,
            "confidence": round(confidence, 4),
            "all_predictions": {
                class_names[i]: round(float(predictions[0][i]), 4)
                for i in range(len(class_names))
            }
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

# ============= Placeholder Endpoints for Other Tasks =============

@app.post("/predict_tabular")
async def predict_tabular(data: dict):
    return {"status": "not_implemented", "message": "Tabular prediction coming soon"}

@app.post("/predict_text")
async def predict_text(text: str):
    return {"status": "not_implemented", "message": "Text prediction coming soon"}

@app.post("/predict_objects")
async def predict_objects(file: UploadFile):
    return {"status": "not_implemented", "message": "Object detection coming soon"}
