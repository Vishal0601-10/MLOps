import logging
from datetime import datetime
from typing import Dict, List

from experiment_tracker import get_tracker
from model_registry import get_registry
from logger import get_logger


logger = get_logger()


class AutoTrainer:
    """Recommends model strategies and orchestrates auto-training plans."""

    def __init__(self):
        self.tracker = get_tracker()
        self.registry = get_registry()
        self.logger = get_logger()

        # Predefined strategies per task type (pure DL, 40+ models)
        self.model_strategies = {
            "image_classification": [
                {
                    "model": "MobileNetV2",
                    "reason": "Fast, lightweight CNN for real-time inference",
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "MobileNetV3",
                    "reason": "Latest mobile architecture with squeeze-and-excitation blocks",
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "EfficientNetB0",
                    "reason": "Balanced accuracy and speed for image classification",
                    "learning_rate": 0.0005,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "EfficientNetB2",
                    "reason": "Improved performance over B0",
                    "learning_rate": 0.0005,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "ResNet50",
                    "reason": "Deep CNN with skip connections for complex patterns",
                    "learning_rate": 0.0001,
                    "batch_size": 8,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "ResNet101",
                    "reason": "Deeper ResNet for more complex feature extraction",
                    "learning_rate": 0.0001,
                    "batch_size": 8,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "DenseNet121",
                    "reason": "Dense connections for gradient flow and fewer parameters",
                    "learning_rate": 0.0005,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "DenseNet169",
                    "reason": "Deeper DenseNet with better feature propagation",
                    "learning_rate": 0.0005,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "InceptionV3",
                    "reason": "Multi-scale feature extraction with inception modules",
                    "learning_rate": 0.0002,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "VGG16",
                    "reason": "Classic deep CNN with small receptive fields",
                    "learning_rate": 0.0001,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "VGG19",
                    "reason": "Deeper VGG variant for enhanced feature learning",
                    "learning_rate": 0.0001,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "XceptionV1",
                    "reason": "Depthwise separable convolutions for efficiency",
                    "learning_rate": 0.0002,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "NASNetMobile",
                    "reason": "Neural architecture search optimized for mobile",
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "NASNetLarge",
                    "reason": "Large NAS model for maximum accuracy",
                    "learning_rate": 0.0005,
                    "batch_size": 8,
                    "epochs": 50,
                    "patience": 5,
                },
            ],
            "tabular": [
                {
                    "model": "DeepNN_3L",
                    "reason": "3-layer neural network with dropout regularization",
                    "hidden_dims": [256, 128, 64],
                    "dropout": 0.3,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 100,
                    "patience": 10,
                },
                {
                    "model": "DeepNN_4L",
                    "reason": "4-layer deep neural network for complex patterns",
                    "hidden_dims": [512, 256, 128, 64],
                    "dropout": 0.3,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 100,
                    "patience": 10,
                },
                {
                    "model": "DeepNN_5L",
                    "reason": "5-layer deep network with batch normalization",
                    "hidden_dims": [512, 256, 128, 64, 32],
                    "dropout": 0.2,
                    "batch_norm": True,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 100,
                    "patience": 10,
                },
                {
                    "model": "WideNN",
                    "reason": "Wide but shallow network for quick learning",
                    "hidden_dims": [1024, 512],
                    "dropout": 0.25,
                    "learning_rate": 0.001,
                    "batch_size": 64,
                    "epochs": 100,
                    "patience": 10,
                },
                {
                    "model": "ResnetTabular",
                    "reason": "Residual connections for tabular data",
                    "hidden_dims": [256, 128, 64, 32],
                    "use_residual": True,
                    "dropout": 0.2,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 100,
                    "patience": 10,
                },
                {
                    "model": "BottleneckNN",
                    "reason": "Bottleneck architecture for feature learning",
                    "hidden_dims": [256, 64, 16, 64, 256],
                    "dropout": 0.2,
                    "learning_rate": 0.0005,
                    "batch_size": 32,
                    "epochs": 100,
                    "patience": 10,
                },
                {
                    "model": "SkipConnectionNN",
                    "reason": "Dense skip connections for better gradient flow",
                    "hidden_dims": [512, 256, 128],
                    "skip_connections": True,
                    "dropout": 0.25,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 100,
                    "patience": 10,
                },
            ],
            "nlp": [
                {
                    "model": "LSTM_SingleLayer",
                    "reason": "Single LSTM layer for sequence modeling",
                    "units": 128,
                    "embedding_dim": 100,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "LSTM_BiDirectional",
                    "reason": "Bidirectional LSTM for context from both directions",
                    "units": 128,
                    "embedding_dim": 100,
                    "bidirectional": True,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "LSTM_Stacked",
                    "reason": "Stacked LSTM layers for deeper learning",
                    "units": [128, 64],
                    "embedding_dim": 100,
                    "learning_rate": 0.0005,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "GRU_SingleLayer",
                    "reason": "Single GRU layer with fewer parameters than LSTM",
                    "units": 128,
                    "embedding_dim": 100,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "GRU_BiDirectional",
                    "reason": "Bidirectional GRU for efficient sequence learning",
                    "units": 128,
                    "embedding_dim": 100,
                    "bidirectional": True,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "GRU_Stacked",
                    "reason": "Stacked GRU layers for complex text patterns",
                    "units": [128, 64],
                    "embedding_dim": 100,
                    "learning_rate": 0.0005,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "CNN_Text",
                    "reason": "1D CNN for local feature extraction from text",
                    "filters": 128,
                    "kernel_sizes": [3, 4, 5],
                    "embedding_dim": 100,
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "LSTM_CNN_Hybrid",
                    "reason": "Hybrid LSTM+CNN combining both advantages",
                    "lstm_units": 128,
                    "cnn_filters": 64,
                    "embedding_dim": 100,
                    "learning_rate": 0.0005,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "Attention_Seq2Seq",
                    "reason": "Sequence-to-sequence with attention mechanism",
                    "units": 128,
                    "embedding_dim": 100,
                    "use_attention": True,
                    "learning_rate": 0.0005,
                    "batch_size": 32,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "Transformer_Small",
                    "reason": "Small transformer for text understanding",
                    "num_heads": 4,
                    "d_model": 256,
                    "embedding_dim": 100,
                    "learning_rate": 0.0005,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "Transformer_Medium",
                    "reason": "Medium transformer for better performance",
                    "num_heads": 8,
                    "d_model": 512,
                    "embedding_dim": 100,
                    "learning_rate": 0.0002,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
            ],
            "object_detection": [
                {
                    "model": "YOLOv5_Small",
                    "reason": "Fast YOLO variant for real-time detection",
                    "size": "s",
                    "learning_rate": 0.001,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "YOLOv5_Medium",
                    "reason": "Medium YOLO for balanced accuracy/speed",
                    "size": "m",
                    "learning_rate": 0.001,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "YOLOv5_Large",
                    "reason": "Large YOLO for maximum accuracy",
                    "size": "l",
                    "learning_rate": 0.0005,
                    "batch_size": 8,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "YOLOv8_Small",
                    "reason": "Latest YOLOv8 small variant",
                    "size": "s",
                    "learning_rate": 0.001,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "YOLOv8_Medium",
                    "reason": "YOLOv8 medium for better performance",
                    "size": "m",
                    "learning_rate": 0.001,
                    "batch_size": 16,
                    "epochs": 50,
                    "patience": 5,
                },
                {
                    "model": "Faster_RCNN",
                    "reason": "Two-stage detector for high accuracy",
                    "backbone": "ResNet50",
                    "learning_rate": 0.0001,
                    "batch_size": 8,
                    "epochs": 40,
                    "patience": 5,
                },
                {
                    "model": "Mask_RCNN",
                    "reason": "Faster R-CNN with instance segmentation",
                    "backbone": "ResNet50",
                    "learning_rate": 0.0001,
                    "batch_size": 8,
                    "epochs": 40,
                    "patience": 5,
                },
                {
                    "model": "RetinaNet",
                    "reason": "One-stage detector with focal loss for class imbalance",
                    "backbone": "ResNet50",
                    "learning_rate": 0.0001,
                    "batch_size": 8,
                    "epochs": 40,
                    "patience": 5,
                },
            ],
        }

        # Tuning knobs
        self.accuracy_threshold = 0.75  # 75% accuracy (tolerant for DL)
        self.retries_per_model = 2      # Try each model twice with different seeds
        self.max_model_attempts = 5     # Max different models to attempt

    def get_recommended_models(self, task_type: str) -> List[Dict]:
        """Return a list of recommended model strategies for a given task type."""
        normalized = (task_type or "").strip().lower()

        # Normalize common variants coming from dataset ingestion / UI
        if normalized in {"image_classification_split", "image_classification_splits"}:
            normalized = "image_classification"
        elif normalized in {"object_detection_split", "object_detection_splits"}:
            normalized = "object_detection"

        return self.model_strategies.get(normalized, [])

    def auto_train(
        self,
        configs: List[Dict],
        task_type: str,
        experiment_name: str = "auto_training",
    ) -> Dict:
        """
        Build a structured training plan combining base configs with model strategies.

        This does not actually train models here; instead it prepares a log/plan
        that your training pipeline can iterate over.
        """
        self.logger.info(f"Starting auto-training planning for {task_type}")
        training_log = {
            "start_time": datetime.now().isoformat(),
            "task_type": task_type,
            "experiment_name": experiment_name,
            "training_attempts": [],
            "best_result": None,
            "final_status": "pending",
        }

        recommended_models = self.get_recommended_models(task_type)

        if not recommended_models:
            self.logger.warning(f"No recommended models for {task_type}")
            training_log["final_status"] = "no_models_available"
            return training_log

        for model_idx, model_strategy in enumerate(
            recommended_models[: self.max_model_attempts]
        ):
            self.logger.info(
                f"Planning model {model_idx + 1}/"
                f"{min(self.max_model_attempts, len(recommended_models))}: "
                f"{model_strategy['model']}"
            )

            for retry in range(self.retries_per_model):
                try:
                    base_config = configs[0] if configs else {}
                    attempt_config = {
                        **base_config,
                        **model_strategy,
                        "attempt": f"{model_strategy['model']}_retry{retry + 1}",
                    }

                    attempt_log = {
                        "model": model_strategy["model"],
                        "retry": retry + 1,
                        "config": attempt_config,
                        "status": "configured",
                    }

                    training_log["training_attempts"].append(attempt_log)
                except Exception as e:
                    self.logger.error(
                        f"Error in planning model {model_strategy['model']} "
                        f"retry {retry + 1}: {str(e)}"
                    )
                    training_log["training_attempts"].append(
                        {
                            "model": model_strategy["model"],
                            "retry": retry + 1,
                            "config": {},
                            "status": "failed",
                            "error": str(e),
                        }
                    )

        training_log["end_time"] = datetime.now().isoformat()
        training_log["final_status"] = "completed"

        return training_log

    def should_finetune(self, accuracy: float) -> bool:
        return accuracy < self.accuracy_threshold

    def get_finetuning_config(self, original_config: Dict, performance: Dict) -> Dict:
        finetuning_config = original_config.copy()

        accuracy = performance.get("val_accuracy", 0)

        if accuracy < self.accuracy_threshold:
            self.logger.info(
                f"Performance below threshold ({accuracy:.2%}). "
                f"Recommending fine-tuning."
            )

            # Adjust parameters for fine-tuning
            if "learning_rate" in finetuning_config:
                finetuning_config["learning_rate"] = (
                    finetuning_config["learning_rate"] * 0.1
                )

            if "epochs" in finetuning_config:
                finetuning_config["epochs"] = int(
                    finetuning_config["epochs"] * 0.5
                )

            if "batch_size" in finetuning_config:
                finetuning_config["batch_size"] = max(
                    8, finetuning_config["batch_size"] // 2
                )

            finetuning_config["is_finetuning"] = True
            finetuning_config["original_accuracy"] = accuracy

            self.logger.info(
                "Fine-tuning config: "
                f"lr={finetuning_config.get('learning_rate')}, "
                f"epochs={finetuning_config.get('epochs')}, "
                f"batch_size={finetuning_config.get('batch_size')}"
            )

        return finetuning_config

    def evaluate_training_session(self, experiment_results: List[Dict]) -> Dict:
        if not experiment_results:
            return {
                "status": "no_results",
                "recommendation": "No training results to evaluate",
            }

        accuracies = [
            exp.get("metrics", {}).get("val_accuracy", 0)
            for exp in experiment_results
        ]
        best_accuracy = max(accuracies)
        avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0

        evaluation = {
            "best_accuracy": best_accuracy,
            "average_accuracy": avg_accuracy,
            "total_experiments": len(experiment_results),
            "improvement_trend": "stable",
        }

        # Analyze trend
        if len(accuracies) > 1:
            improvements = [
                accuracies[i] - accuracies[i - 1]
                for i in range(1, len(accuracies))
            ]
            avg_improvement = sum(improvements) / len(improvements)

            if avg_improvement > 0.02:  # >2% improvement
                evaluation["improvement_trend"] = "improving"
            elif avg_improvement < -0.02:  # <-2% degradation
                evaluation["improvement_trend"] = "degrading"

        recommendations = []

        if best_accuracy < self.accuracy_threshold:
            recommendations.append(
                "Low accuracy - consider data augmentation or different model"
            )
            recommendations.append("Try fine-tuning with lower learning rate")
        elif best_accuracy < 0.85:
            recommendations.append(
                "Good performance - consider fine-tuning for improvement"
            )
        else:
            recommendations.append(
                "Excellent performance - model ready for production"
            )

        if evaluation["improvement_trend"] == "improving":
            recommendations.append(
                "Training is showing improvement - continue with current approach"
            )
        elif evaluation["improvement_trend"] == "degrading":
            recommendations.append(
                "Training quality degrading - review data and configurations"
            )

        evaluation["recommendations"] = recommendations

        return evaluation


_auto_trainer = None


def get_auto_trainer() -> AutoTrainer:
    global _auto_trainer
    if _auto_trainer is None:
        _auto_trainer = AutoTrainer()
    return _auto_trainer

