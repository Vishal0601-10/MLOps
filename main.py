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
import os
tracker = get_tracker()
registry = get_registry()

DATASET_PATH = "dataset"

logger.info("=" * 60)
logger.info("AutoVision ML Pipeline Started")
logger.info("=" * 60)

try:
    task_type = detect_task(DATASET_PATH)
    logger.info(f"Detected task: {task_type}")
    
    metadata = analyze_dataset(DATASET_PATH) if task_type == "image_classification" else {}
    logger.info(f"Dataset metadata: {metadata}")
    
    configs = generate_training_plan(metadata, task_type)
    logger.info(f"Generated {len(configs)} training configurations")
    
    best_metric = 0
    best_config = None
    best_experiment_id = None
    best_model_file = None
    
    os.makedirs("experiments", exist_ok=True)
    
    for idx, config in enumerate(configs, 1):
        experiment_id = str(uuid.uuid4())
        exp_path = os.path.join("experiments", experiment_id)
        os.makedirs(exp_path, exist_ok=True)
        
        # Setup experiment-specific logger
        exp_logger = setup_logging(experiment_id)
        
        exp_logger.info(f"Starting experiment {idx}/{len(configs)}")
        exp_logger.info(f"Configuration: {config}")
        
        try:
            if task_type == "image_classification":
                metrics = train_image_model(config, DATASET_PATH)
                model_file = "model.h5"
            
            elif task_type == "tabular":
                metrics = train_tabular_model(config, DATASET_PATH)
                model_file = "model.pkl"
            
            elif task_type == "nlp":
                metrics = train_nlp_model(config, DATASET_PATH)
                model_file = "nlp_model.pkl"
            
            elif task_type == "object_detection":
                metrics = train_detection_model(config, DATASET_PATH)
                model_file = None
            
            exp_logger.info(f"Metrics: {metrics}")
            
            # Save config and metrics
            with open(os.path.join(exp_path, "config.json"), "w") as f:
                json.dump(config, f, indent=2)
            
            with open(os.path.join(exp_path, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            
            # Track experiment
            tracker.record_experiment(
                experiment_id=experiment_id,
                task_type=task_type,
                config=config,
                metrics=metrics,
                status="completed"
            )
            
            metric_value = list(metrics.values())[0]
            
            if metric_value > best_metric:
                best_metric = metric_value
                best_config = config
                best_experiment_id = experiment_id
                best_model_file = model_file
                exp_logger.info(f"New best model found! Score: {best_metric}")
        
        except Exception as e:
            exp_logger.error(f"Experiment failed: {e}")
            tracker.record_experiment(
                experiment_id=experiment_id,
                task_type=task_type,
                config=config,
                metrics={"error": str(e)},
                status="failed"
            )
    
    logger.info("=" * 60)
    logger.info(f"Best Config: {best_config}")
    logger.info(f"Best Score: {best_metric}")
    logger.info(f"Best Experiment ID: {best_experiment_id}")
    logger.info("=" * 60)
    
    # Register best model
    if best_experiment_id and best_model_file:
        try:
            registry.register_model(
                source_path=best_model_file,
                task_type=task_type,
                experiment_id=best_experiment_id,
                metrics={list(tracker.get_best_experiment(task_type).get("metrics", {}).items())[0][0]: best_metric},
                config=best_config
            )
            logger.info(f"Best model registered successfully")
            
            # Also save to old production path for backward compatibility
            os.makedirs("registry", exist_ok=True)
            shutil.copy(best_model_file, "registry/production_model.h5")
            logger.info("Best model saved to registry/production_model.h5")
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
    
    logger.info("AutoVision ML Pipeline Completed Successfully")
    print("\n✓ Pipeline completed. Check logs/ for detailed information.")

except Exception as e:
    logger.error(f"Pipeline error: {e}", exc_info=True)
    print(f"\n✗ Pipeline error: {e}")
