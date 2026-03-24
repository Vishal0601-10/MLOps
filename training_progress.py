import json
import os
from pathlib import Path
from datetime import datetime
import tensorflow as tf


class TrainingProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, experiment_id, model_name, log_file=None):
        super().__init__()
        self.experiment_id = experiment_id
        self.model_name = model_name
        self.log_file = log_file or f"experiments/{experiment_id}/training_progress.json"
        self.epoch_logs = []
        self.start_time = datetime.now()
        
        # Create directory if needed
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        
        # Initialize progress file
        self._save_progress()
    
    def _save_progress(self):
        progress_data = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,
            "start_time": self.start_time.isoformat(),
            "last_updated": datetime.now().isoformat(),
            "epochs": self.epoch_logs,
            "total_epochs": len(self.epoch_logs),
            "status": "training" if len(self.epoch_logs) > 0 else "starting"
        }
        
        try:
            with open(self.log_file, 'w') as f:
                json.dump(progress_data, f, indent=2)
        except Exception as e:
            print(f"Error saving progress: {e}")
    
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        
        epoch_data = {
            "epoch": epoch + 1,
            "loss": float(logs.get('loss', 0)),
            "accuracy": float(logs.get('accuracy', 0)),
            "val_loss": float(logs.get('val_loss', 0)),
            "val_accuracy": float(logs.get('val_accuracy', 0)),
            "timestamp": datetime.now().isoformat()
        }
        
        self.epoch_logs.append(epoch_data)
        self._save_progress()
    
    def on_train_end(self, logs=None):
        progress_data = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,
            "start_time": self.start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "epochs": self.epoch_logs,
            "total_epochs": len(self.epoch_logs),
            "status": "completed"
        }
        
        try:
            with open(self.log_file, 'w') as f:
                json.dump(progress_data, f, indent=2)
        except Exception as e:
            print(f"Error saving final progress: {e}")


class TrainingProgressTracker:
    def __init__(self, experiment_id, model_name):
        self.experiment_id = experiment_id
        self.model_name = model_name
        self.log_file = f"experiments/{experiment_id}/training_progress.json"
        self.epoch_logs = []
        self.start_time = datetime.now()
        
        # Create directory if needed
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        
        self.save_progress()
    
    def log_epoch(self, epoch, loss=None, accuracy=None, val_loss=None, val_accuracy=None):
        epoch_data = {
            "epoch": epoch,
            "loss": float(loss) if loss is not None else None,
            "accuracy": float(accuracy) if accuracy is not None else None,
            "val_loss": float(val_loss) if val_loss is not None else None,
            "val_accuracy": float(val_accuracy) if val_accuracy is not None else None,
            "timestamp": datetime.now().isoformat()
        }
        
        self.epoch_logs.append(epoch_data)
        self.save_progress()
    
    def save_progress(self):
        progress_data = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,
            "start_time": self.start_time.isoformat(),
            "last_updated": datetime.now().isoformat(),
            "epochs": self.epoch_logs,
            "total_epochs": len(self.epoch_logs),
            "status": "training" if len(self.epoch_logs) > 0 else "starting"
        }
        
        try:
            with open(self.log_file, 'w') as f:
                json.dump(progress_data, f, indent=2)
        except Exception as e:
            print(f"Error saving progress: {e}")
    
    def finish(self):
        progress_data = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,
            "start_time": self.start_time.isoformat(),
            "end_time": datetime.now().isoformat(),
            "epochs": self.epoch_logs,
            "total_epochs": len(self.epoch_logs),
            "status": "completed"
        }
        
        try:
            with open(self.log_file, 'w') as f:
                json.dump(progress_data, f, indent=2)
        except Exception as e:
            print(f"Error finishing progress: {e}")


def get_training_progress(experiment_id):
    log_file = f"experiments/{experiment_id}/training_progress.json"
    
    try:
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error reading progress: {e}")
    
    return None


def delete_training_progress(experiment_id):
    log_file = f"experiments/{experiment_id}/training_progress.json"
    try:
        if os.path.exists(log_file):
            os.remove(log_file)
    except Exception as e:
        print(f"Error deleting progress: {e}")
