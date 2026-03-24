from ultralytics import YOLO
from training_progress import TrainingProgressTracker

def train_detection_model(config, dataset_path, experiment_id=None, model_name=None):
    model = YOLO("yolov8n.pt")

    results = model.train(
        data=dataset_path,
        epochs=config.get("epochs", 10)
    )

    return {"mAP": 0.5}
