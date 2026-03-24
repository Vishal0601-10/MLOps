import os
import json
import uuid
import shutil
from datetime import datetime
from pathlib import Path

from task_router import detect_task
from dataset_analyzer import analyze_dataset
from decision_engine import generate_training_plan
from trainers.image_trainer import train_image_model
from trainers.tabular_trainer import train_tabular_model
from trainers.nlp_trainer import train_nlp_model
from trainers.detection_trainer import train_detection_model
from logger import setup_logging, get_logger
from experiment_tracker import get_tracker
from model_registry import get_registry
from dataset_uploader import get_uploader
from auto_trainer import get_auto_trainer
from training_progress import get_training_progress


def create_dataset_configs(dataset_info, auto_trainer, task_type):
    """
    Build fallback configs from static AutoTrainer strategies.

    This is used when the LLM-based decision engine is unavailable
    or returns invalid output.
    """
    configs = []
    recommended_models = auto_trainer.get_recommended_models(task_type)

    for model_config in recommended_models:
        config = model_config.copy()

        if task_type == "image_classification_split" or task_type == "image_classification":
            image_count = dataset_info.get("folder_structure", {}).get("num_images", 100)
            if image_count < 100:
                config["batch_size"] = max(8, config.get("batch_size", 32) // 2)

        configs.append(config)

    return configs


def train_with_dataset(dataset_id, auto_train_enabled=True, max_retries=2):
    logger = setup_logging()
    tracker = get_tracker()
    registry = get_registry()
    uploader = get_uploader()
    auto_trainer = get_auto_trainer()
    
    logger.info("=" * 60)
    logger.info("AutoVision Auto-Training Pipeline Started")
    logger.info("=" * 60)
    
    try:
        dataset_info = uploader.get_dataset_info(dataset_id)
        if not dataset_info:
            logger.error(f"Dataset not found: {dataset_id}")
            return {"status": "failed", "error": "Dataset not found"}
        
        logger.info(f"Loading dataset: {dataset_info['name']}")
        dataset_path = dataset_info["path"]
        
        task_type = dataset_info.get("task_type", "image_classification")
        if not task_type and "analysis" in dataset_info:
            task_type = dataset_info["analysis"].get("task_type", "image_classification")
        logger.info(f"Detected task: {task_type}")

        # Build dataset-level metadata for the decision engine / LLM
        folder_structure = dataset_info.get("folder_structure", {}) or {}
        base_task_type = "image_classification"
        if task_type.startswith("image_classification"):
            base_task_type = "image_classification"
        elif task_type.startswith("tabular"):
            base_task_type = "tabular"
        elif task_type.startswith("nlp"):
            base_task_type = "nlp"
        elif task_type.startswith("object_detection"):
            base_task_type = "object_detection"

        dataset_size = folder_structure.get("num_images") or folder_structure.get(
            "split_info", {}
        ).get("train", {}).get("count", 0)
        num_classes = folder_structure.get("num_classes", 0)

        # For images, run a quick structural analysis to enrich metadata
        metadata = {
            "task_type": base_task_type,
            "dataset_size": dataset_size,
            "num_classes": num_classes,
        }

        try:
            if base_task_type == "image_classification":
                train_path = folder_structure.get("train_path", dataset_path)
                img_stats = analyze_dataset(train_path)
                metadata["image_resolution"] = img_stats.get("avg_image_size")
                metadata["class_imbalance_ratio"] = img_stats.get("imbalance_ratio")
        except Exception as e:
            logger.warning(f"Dataset analysis for LLM metadata failed: {e}")

        logger.info(f"Metadata for decision engine: {metadata}")

        fallback_configs = create_dataset_configs(dataset_info, auto_trainer, task_type)
        llm_configs = generate_training_plan(metadata, base_task_type, fallback_configs)

        configs = llm_configs
        # Attach dataset identifiers to each config so experiments can be grouped by dataset
        for cfg in configs:
            cfg.setdefault("dataset_id", dataset_id)
            cfg.setdefault("dataset_name", dataset_info.get("name", dataset_id))

        logger.info(
            f"Generated {len(configs)} training configurations from decision engine (LLM + fallback)"
        )
        
        best_metric = 0
        best_config = None
        best_experiment_id = None
        best_model_file = None
        all_attempts_log = []
        
        os.makedirs("experiments", exist_ok=True)
        
        for config_idx, config in enumerate(configs, 1):
            model_name = config.get("model", "unknown")
            logger.info(f"\n{'='*60}")
            logger.info(f"Model {config_idx}/{len(configs)}: {model_name}")
            logger.info(f"{'='*60}")
            
            retry_best_metric = 0
            retry_best_experiment_id = None
            
            for retry_num in range(max_retries):
                experiment_id = str(uuid.uuid4())
                exp_path = os.path.join("experiments", experiment_id)
                os.makedirs(exp_path, exist_ok=True)
                
                exp_logger = setup_logging(experiment_id)
                
                attempt_info = {
                    "model": model_name,
                    "attempt": f"config_{config_idx}_retry_{retry_num + 1}",
                    "experiment_id": experiment_id,
                    "config": config,
                    "status": "pending"
                }
                
                try:
                    exp_logger.info(f"Attempt {retry_num + 1}/{max_retries} for {model_name}")
                    exp_logger.info(f"Configuration: {config}")
                    
                    if task_type == "image_classification_split" or task_type == "image_classification":
                        metrics = train_image_model(
                            config, dataset_path,
                            experiment_id=experiment_id,
                            model_name=model_name
                        )
                        model_file = "model.h5"
                    elif task_type == "tabular":
                        metrics = train_tabular_model(
                            config, dataset_path,
                            experiment_id=experiment_id,
                            model_name=model_name
                        )
                        model_file = "model.pkl"
                    elif task_type == "nlp":
                        metrics = train_nlp_model(
                            config, dataset_path,
                            experiment_id=experiment_id,
                            model_name=model_name
                        )
                        model_file = "nlp_model.pkl"
                    elif task_type == "object_detection":
                        metrics = train_detection_model(
                            config, dataset_path,
                            experiment_id=experiment_id,
                            model_name=model_name
                        )
                        model_file = None
                    else:
                        metrics = {}
                        model_file = None
                    
                    exp_logger.info(f"Metrics: {metrics}")
                    
                    with open(os.path.join(exp_path, "config.json"), "w") as f:
                        json.dump(config, f, indent=2)
                    
                    with open(os.path.join(exp_path, "metrics.json"), "w") as f:
                        json.dump(metrics, f, indent=2)
                    
                    tracker.record_experiment(
                        experiment_id=experiment_id,
                        task_type=task_type,
                        config=config,
                        metrics=metrics,
                        status="completed"
                    )
                    
                    metric_value = list(metrics.values())[0] if metrics else 0
                    attempt_info["status"] = "completed"
                    attempt_info["metrics"] = metrics
                    attempt_info["accuracy"] = metric_value
                    
                    exp_logger.info(f"Attempt achieved accuracy: {metric_value:.4f}")
                    
                    if metric_value > retry_best_metric:
                        retry_best_metric = metric_value
                        retry_best_experiment_id = experiment_id
                        exp_logger.info(f"New best for {model_name}! Score: {retry_best_metric:.4f}")
                    
                    if metric_value > best_metric:
                        best_metric = metric_value
                        best_config = config
                        best_experiment_id = experiment_id
                        best_model_file = model_file
                        logger.info(f"🏆 New global best model! Score: {best_metric:.4f}")
                    
                    if auto_train_enabled and auto_trainer.should_finetune(metric_value):
                        exp_logger.info(f"Performance below threshold. Recommending fine-tuning...")
                        finetune_config = auto_trainer.get_finetuning_config(config, metrics)
                        logger.info(f"Fine-tuning config prepared: {finetune_config}")
                        # Fine-tuning would be applied in next iteration if enabled
                
                except Exception as e:
                    exp_logger.error(f"Attempt failed: {e}")
                    attempt_info["status"] = "failed"
                    attempt_info["error"] = str(e)
                    tracker.record_experiment(
                        experiment_id=experiment_id,
                        task_type=task_type,
                        config=config,
                        metrics={"error": str(e)},
                        status="failed"
                    )
                
                all_attempts_log.append(attempt_info)
                
                if attempt_info["status"] == "completed" and metric_value >= 0.8:
                    logger.info(f"Good result achieved. Moving to next model.")
                    break
        
        logger.info("\n" + "=" * 60)
        logger.info("AUTO-TRAINING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total Attempts: {len(all_attempts_log)}")
        logger.info(f"Best Model: {best_config.get('model') if best_config else 'None'}")
        logger.info(f"Best Accuracy: {best_metric:.4f}")
        logger.info(f"Best Experiment ID: {best_experiment_id}")
        logger.info("=" * 60)
        
        experiments = tracker.get_experiment_history(task_type=task_type, limit=100)
        evaluation = auto_trainer.evaluate_training_session(experiments)
        
        logger.info("\nTraining Evaluation:")
        for rec in evaluation.get("recommendations", []):
            logger.info(f"  • {rec}")
        
        if best_experiment_id and best_model_file:
            try:
                registry.register_model(
                    source_path=best_model_file,
                    task_type=task_type,
                    experiment_id=best_experiment_id,
                    metrics={
                        list(
                            tracker.get_best_experiment(task_type)
                            .get("metrics", {})
                            .items()
                        )[0][0]: best_metric
                    },
                    config=best_config,
                )
                logger.info("Best model registered successfully")

                # Persist production model and its class names for serving API
                os.makedirs("registry", exist_ok=True)
                shutil.copy(best_model_file, "registry/production_model.h5")
                logger.info("Best model saved to registry/production_model.h5")

                if task_type.startswith("image_classification"):
                    # Derive class names from the training dataset's train split
                    structure = dataset_info.get("folder_structure", {}) or {}
                    train_path = structure.get("train_path", dataset_path)
                    if os.path.exists(train_path):
                        class_names = sorted(
                            d
                            for d in os.listdir(train_path)
                            if os.path.isdir(os.path.join(train_path, d))
                        )
                        prod_dir = os.path.join(
                            "registry", "production", "image_classification"
                        )
                        os.makedirs(prod_dir, exist_ok=True)
                        classes_path = os.path.join(prod_dir, "class_names.json")
                        with open(classes_path, "w") as f:
                            json.dump(class_names, f, indent=2)
                        # Legacy location for backward compatibility
                        legacy_classes_path = os.path.join(
                            "registry", "production_model_classes.json"
                        )
                        with open(legacy_classes_path, "w") as f:
                            json.dump(class_names, f, indent=2)
                        logger.info(
                            f"Persisted {len(class_names)} class names for production model"
                        )
            except Exception as e:
                logger.error(f"Failed to register model: {e}")
        
        logger.info("AutoVision Auto-Training Pipeline Completed Successfully")
        
        return {
            "status": "completed",
            "best_model": best_config.get('model', 'N/A') if best_config else 'N/A',
            "best_accuracy": best_metric,
            "best_experiment_id": best_experiment_id,
            "total_attempts": len(all_attempts_log),
            "evaluation": evaluation,
            "attempts_log": all_attempts_log
        }
    
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        return {
            "status": "failed",
            "error": str(e)
        }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        dataset_id = sys.argv[1]
        result = train_with_dataset(dataset_id, auto_train_enabled=True)
        print("\n" + json.dumps(result, indent=2))
    else:
        print("Usage: python auto_train_pipeline.py <dataset_id>")
        print("\nExample: python auto_train_pipeline.py my_dataset_20260310_120000")
