import json
import os
import shutil
import uuid
from datetime import datetime
from typing import Any, Dict, List

from dataset_analyzer import analyze_dataset
from decision_engine import generate_training_plan
from experiment_tracker import get_tracker
from llm_replanner import LLMReplanner
from logger import get_logger
from metric_watchdog import MetricWatchdog
from model_registry import get_registry
from trainers.image_trainer import train_image_model
from trainers.nlp_trainer import train_nlp_model
from trainers.tabular_trainer import train_tabular_model
from dataset_uploader import get_uploader
from auto_trainer import get_auto_trainer
from models import TrainingFailure
from paths import EXPERIMENTS_DIR, REGISTRY_DIR, atomic_write_json, run_dir


def create_dataset_configs(dataset_info: Dict[str, Any], auto_trainer, task_type: str) -> List[Dict[str, Any]]:
    configs = []
    for model_config in auto_trainer.get_recommended_models(task_type):
        cfg = dict(model_config)
        if task_type.startswith("image_classification"):
            image_count = dataset_info.get("folder_structure", {}).get("num_images", 100)
            if image_count < 100:
                cfg["batch_size"] = max(8, int(cfg.get("batch_size", 32)) // 2)
        configs.append(cfg)
    return configs


def _safe_metric(metrics: Dict[str, Any]) -> float:
    try:
        return float(metrics.get("val_accuracy", 0.0) or 0.0)
    except Exception:
        return 0.0


def _promote_best_run(
    dataset_id: str,
    task_type: str,
    best_run_id: str,
    best_config: Dict[str, Any],
    best_metric: float,
    registry,
) -> None:
    """
    Register and promote best run to registry/production/<task_type>/ atomically.
    """
    from pathlib import Path

    rp = run_dir(dataset_id, best_run_id)
    model_candidates = [rp / "model.h5", rp / "model.pkl", rp / "nlp_model" / "config.json"]
    source = next((p for p in model_candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(f"No model artifact found in run {best_run_id}")

    # Register only file artifacts in model registry.
    if source.is_file():
        registry.register_model(
            source_path=str(source),
            task_type=task_type,
            experiment_id=best_run_id,
            metrics={"val_accuracy": best_metric},
            config=best_config or {},
        )

    prod_dir = REGISTRY_DIR / "production" / task_type
    prod_dir.mkdir(parents=True, exist_ok=True)

    # Copy main model artifact(s).
    if (rp / "model.h5").exists():
        shutil.copy2(rp / "model.h5", prod_dir / "model.h5")
    if (rp / "model.pkl").exists():
        shutil.copy2(rp / "model.pkl", prod_dir / "model.pkl")
    if (rp / "nlp_model").exists():
        nlp_dst = prod_dir / "nlp_model"
        if nlp_dst.exists():
            shutil.rmtree(nlp_dst, ignore_errors=True)
        shutil.copytree(rp / "nlp_model", nlp_dst)

    # Copy class names artifact if available.
    class_file = rp / "class_names.json"
    if class_file.exists():
        shutil.copy2(class_file, prod_dir / "class_names.json")

    # Atomic manifest update
    manifest_path = REGISTRY_DIR / "production" / "manifest.json"
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest.setdefault("production", {})
    manifest["production"][task_type] = {
        "dataset_id": dataset_id,
        "run_id": best_run_id,
        "val_accuracy": float(best_metric),
        "promoted_at": datetime.utcnow().isoformat(),
        "artifact_dir": str(prod_dir),
    }
    atomic_write_json(manifest_path, manifest)


def train_with_dataset(dataset_id, auto_train_enabled=True, max_retries=2):
    logger = get_logger("auto_train_pipeline", dataset_id=dataset_id)
    tracker = get_tracker()
    registry = get_registry()
    uploader = get_uploader()
    auto_trainer = get_auto_trainer()
    replanner = LLMReplanner()

    logger.info("=" * 60)
    logger.info("AutoVision Auto-Training Pipeline Started")
    logger.info("=" * 60)

    try:
        dataset_info = uploader.get_dataset_info(dataset_id)
        if not dataset_info:
            logger.error(f"Dataset not found: {dataset_id}")
            return {"status": "failed", "error": "Dataset not found"}

        dataset_path = dataset_info["path"]
        task_type = dataset_info.get("task_type", "image_classification")
        logger.info(f"Loading dataset {dataset_info.get('name')} ({dataset_id}) task={task_type}")

        folder_structure = dataset_info.get("folder_structure", {}) or {}
        base_task_type = "image_classification"
        if task_type.startswith("tabular"):
            base_task_type = "tabular"
        elif task_type.startswith("nlp"):
            base_task_type = "nlp"
        elif task_type.startswith("object_detection"):
            base_task_type = "object_detection"

        metadata = {
            "task_type": base_task_type,
            "dataset_size": folder_structure.get("num_images", 0),
            "num_classes": folder_structure.get("num_classes", 0),
        }
        try:
            if base_task_type == "image_classification":
                # After preprocessing, canonical split is at <dataset_path>/train
                train_path = os.path.join(dataset_path, "train") if os.path.exists(os.path.join(dataset_path, "train")) else dataset_path
                img_stats = analyze_dataset(train_path)
                metadata["image_resolution"] = img_stats.get("avg_image_size")
                metadata["class_imbalance_ratio"] = img_stats.get("imbalance_ratio")
        except Exception as e:
            logger.warning(f"Could not enrich metadata with analyzer stats: {e}")

        fallback_configs = create_dataset_configs(dataset_info, auto_trainer, task_type)
        configs = generate_training_plan(metadata, base_task_type, fallback_configs)
        # Always evaluate up to 5 config slots. If LLM returns fewer, pad with fallback configs.
        for fb in fallback_configs:
            if len(configs) >= 5:
                break
            if not any((c.get("model") == fb.get("model")) for c in configs):
                configs.append(dict(fb))
        configs = configs[:5]
        for cfg in configs:
            cfg.setdefault("dataset_id", dataset_id)
            cfg.setdefault("dataset_name", dataset_info.get("name", dataset_id))
        logger.info(f"Generated {len(configs)} configs for training")

        best_metric = 0.0
        best_config = None
        best_run_id = None
        best_model_file = None
        all_attempts = []

        os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
        os.makedirs(REGISTRY_DIR, exist_ok=True)

        for config_slot in range(len(configs)):
            config = dict(configs[config_slot])
            success = False
            for attempt in range(max_retries + 1):
                run_id = str(uuid.uuid4())
                run_path = run_dir(dataset_id, run_id)
                run_path.mkdir(parents=True, exist_ok=True)
                started_at = datetime.now()
                model_name = config.get("model", "unknown")
                reason = config.get("reason", "")
                watchdog = MetricWatchdog(run_id=run_id, dataset_id=dataset_id, config=config)
                metrics: Dict[str, Any] = {}
                status = "completed"
                failure_reason = ""
                model_file = None
                class_names = None

                logger.info(f"[Slot {config_slot}] Attempt {attempt + 1}/{max_retries + 1}: {model_name}")
                tracker.mark_run_started(
                    dataset_id=dataset_id,
                    run_id=run_id,
                    task_type=task_type,
                    config=config,
                    llm_reasoning=reason,
                )
                try:
                    if task_type.startswith("image_classification"):
                        model_file = str(run_path / "model.h5")
                        class_file = str(run_path / "class_names.json")
                        metrics = train_image_model(
                            config=config,
                            dataset_path=dataset_path,
                            dataset_id=dataset_id,
                            experiment_id=run_id,
                            model_name=model_name,
                            extra_callbacks=[watchdog],
                            output_model_path=model_file,
                            class_names_path=class_file,
                        )
                        class_names = metrics.get("class_names", [])
                    elif task_type.startswith("tabular"):
                        metrics = train_tabular_model(
                            config,
                            dataset_path,
                            experiment_id=run_id,
                            model_name=model_name,
                            dataset_id=dataset_id,
                        )
                        model_file = str(run_path / "model.pkl")
                    elif task_type.startswith("nlp"):
                        metrics = train_nlp_model(
                            config,
                            dataset_path,
                            experiment_id=run_id,
                            model_name=model_name,
                            dataset_id=dataset_id,
                        )
                        model_file = str(run_path / "nlp_model")
                    elif task_type.startswith("object_detection"):
                        from trainers.detection_trainer import train_detection_model
                        metrics = train_detection_model(config, dataset_path, experiment_id=run_id, model_name=model_name)
                    else:
                        raise TrainingFailure(
                            reason="unsupported_task_type",
                            epoch_metrics=[],
                            message=f"Unsupported task type: {task_type}",
                        )
                except Exception as e:
                    status = "failed"
                    failure_reason = str(e)
                    metrics = {"error": str(e)}

                if watchdog.failed:
                    status = "failed"
                    failure_reason = watchdog.failure_reason or failure_reason or "watchdog_failure"

                duration = (datetime.now() - started_at).total_seconds()
                epoch_metrics = watchdog.epoch_metrics
                if not epoch_metrics:
                    epoch_metrics = [
                        {
                            "epoch": 1,
                            "train_loss": metrics.get("loss", 0.0),
                            "val_loss": metrics.get("val_loss", 0.0),
                            "val_accuracy": metrics.get("val_accuracy", 0.0),
                            "timestamp": datetime.now().isoformat(),
                        }
                    ]

                tracker.record_run(
                    dataset_id=dataset_id,
                    run_id=run_id,
                    task_type=task_type,
                    config=config,
                    epoch_metrics=epoch_metrics,
                    llm_reasoning=reason,
                    status=status,
                    duration_seconds=duration,
                    failure_reason=failure_reason,
                    model_artifact_path=model_file,
                    class_names=class_names,
                )

                acc = max(_safe_metric(metrics), max(float(m.get("val_accuracy", 0.0) or 0.0) for m in epoch_metrics))
                all_attempts.append(
                    {
                        "run_id": run_id,
                        "slot": config_slot,
                        "attempt": attempt + 1,
                        "model": model_name,
                        "status": status,
                        "failure_reason": failure_reason,
                        "accuracy": acc,
                        "config": config,
                    }
                )

                if status == "completed":
                    if acc > best_metric:
                        best_metric = acc
                        best_config = dict(config)
                        best_run_id = run_id
                        best_model_file = model_file
                    success = True
                    break

                if attempt < max_retries:
                    config = replanner.replan(
                        original_config=config,
                        failure_reason=failure_reason or "failed",
                        epoch_metrics=epoch_metrics,
                        dataset_stats=metadata,
                    )
                    config["dataset_id"] = dataset_id
                    config["dataset_name"] = dataset_info.get("name", dataset_id)
                else:
                    logger.error(f"Config slot {config_slot} exhausted retries")
            if not success:
                logger.warning(f"Config slot {config_slot} failed after retries")

        # Fallback best-run selection from recorded runs if no explicit success path set best_run_id.
        if not best_run_id:
            recorded_best = tracker.get_best_run(dataset_id)
            if recorded_best:
                best_run_id = recorded_best.get("run_id")
                best_metric = float(recorded_best.get("best_val_accuracy", 0.0) or 0.0)
                best_config = tracker.get_run_detail(dataset_id, best_run_id).get("config", {}) if best_run_id else {}

        if best_run_id:
            try:
                _promote_best_run(
                    dataset_id=dataset_id,
                    task_type=task_type,
                    best_run_id=best_run_id,
                    best_config=best_config or {},
                    best_metric=best_metric,
                    registry=registry,
                )
                logger.info("Best model registered and promoted to production.")
            except Exception as e:
                logger.error(f"Best-model registration failed: {e}")

        experiments = tracker.get_experiment_history(task_type=task_type, limit=200)
        evaluation = auto_trainer.evaluate_training_session(experiments)
        return {
            "status": "completed",
            "best_model": (best_config or {}).get("model", "N/A"),
            "best_accuracy": best_metric,
            "best_experiment_id": best_run_id,
            "total_attempts": len(all_attempts),
            "evaluation": evaluation,
            "attempts_log": all_attempts,
        }
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        return {"status": "failed", "error": str(e)}


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        ds_id = sys.argv[1]
        out = train_with_dataset(ds_id, auto_train_enabled=True)
        get_logger("auto_train_pipeline").info(json.dumps(out, indent=2))
    else:
        get_logger("auto_train_pipeline").info("Usage: python auto_train_pipeline.py <dataset_id>")
