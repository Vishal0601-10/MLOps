import shutil
from pathlib import Path
from ultralytics import YOLO
from training_progress import TrainingProgressTracker


def train_detection_model(config, dataset_path, experiment_id=None, model_name=None):
    """
    Train YOLOv8 object detection model using ultralytics.

    Args:
        config: Training config dict with keys: model_size, epochs, input_size, batch_size, learning_rate
        dataset_path: Path to dataset with dataset.yaml
        experiment_id: Run ID for tracking
        model_name: Model name (unused, for compatibility)

    Returns:
        Dict with val_accuracy (mAP50) and other metrics
    """
    model_size = config.get("model_size", "n")  # n/s/m/l/x
    yaml_path = Path(dataset_path).resolve() / "dataset.yaml"
    artifacts_dir = Path(dataset_path).resolve() / "training_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Initialize YOLOv8 model
    model = YOLO(f"yolov8{model_size}.pt")

    # Train
    results = model.train(
        data=str(yaml_path),
        epochs=config.get("epochs", 10),
        imgsz=config.get("input_size", 640),
        batch=config.get("batch_size", 16),
        lr0=config.get("learning_rate", 0.01),
        project=str(artifacts_dir),
        name="train",
        exist_ok=True,
        verbose=False,
    )

    # Extract mAP50 as primary metric
    results_dict = results.results_dict if hasattr(results, 'results_dict') else {}
    val_accuracy = float(results_dict.get("metrics/mAP50(B)", 0.0))

    # Copy best weights to artifacts dir
    best_weights = Path(artifacts_dir) / "train" / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, Path(artifacts_dir) / "model.pt")

    return {
        "val_accuracy": val_accuracy,
        "map50": val_accuracy,
        "model_size": model_size,
        "epochs": config.get("epochs", 10),
    }

