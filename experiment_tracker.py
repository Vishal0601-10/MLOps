import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from logger import get_logger
from paths import (
    EXPERIMENTS_DIR,
    dataset_runs_dir,
    run_dir,
    UPLOADED_DATASETS_DIR,
    ensure_base_dirs,
)


class ExperimentTracker:
    def __init__(self):
        self.logger = get_logger()
        ensure_base_dirs()
        self.results_file = str(EXPERIMENTS_DIR / "results.json")
        self.global_index = self._load_global_index()

    def _atomic_write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)

    def _safe_read_json(self, path: Path, default: Any) -> Any:
        try:
            if path.exists():
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            self.logger.error(f"Failed to read json {path}: {e}")
        return default

    def _load_global_index(self) -> Dict[str, Dict[str, Any]]:
        data = self._safe_read_json(Path(self.results_file), {})
        return data if isinstance(data, dict) else {}

    def _save_global_index(self) -> None:
        try:
            self._atomic_write_json(Path(self.results_file), self.global_index)
        except Exception as e:
            self.logger.error(f"Failed to save global results index: {e}")

    def _dataset_index_path(self, dataset_id: str) -> Path:
        return UPLOADED_DATASETS_DIR / dataset_id / "runs_index.json"

    def _load_dataset_runs_index(self, dataset_id: str) -> List[Dict[str, Any]]:
        data = self._safe_read_json(self._dataset_index_path(dataset_id), [])
        return data if isinstance(data, list) else []

    def _save_dataset_runs_index(self, dataset_id: str, items: List[Dict[str, Any]]) -> None:
        self._atomic_write_json(self._dataset_index_path(dataset_id), items)

    def _extract_best_accuracy(self, epoch_metrics: List[Dict[str, Any]]) -> float:
        best = 0.0
        for row in epoch_metrics:
            try:
                v = float(row.get("val_accuracy", 0.0) or 0.0)
                if v > best:
                    best = v
            except Exception:
                continue
        return best

    def record_run(
        self,
        dataset_id: str,
        run_id: str,
        task_type: str,
        config: Dict[str, Any],
        epoch_metrics: List[Dict[str, Any]],
        llm_reasoning: str,
        status: str,
        duration_seconds: float,
        failure_reason: str = "",
        model_artifact_path: Optional[str] = None,
        class_names: Optional[List[str]] = None,
    ) -> None:
        run_path = run_dir(dataset_id, run_id)
        run_path.mkdir(parents=True, exist_ok=True)

        # Persist run artifacts and metadata.
        self._atomic_write_json(run_path / "config.json", config)
        self._atomic_write_json(run_path / "metrics_per_epoch.json", epoch_metrics)
        (run_path / "llm_reasoning.txt").write_text(llm_reasoning or "", encoding="utf-8")

        # Best-effort artifact copies (never abort run recording).
        if model_artifact_path and Path(model_artifact_path).exists():
            try:
                src = Path(model_artifact_path)
                dst = run_path / "model.h5"
                # Avoid "copy onto itself" on Windows.
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
            except Exception as e:
                self.logger.error(f"Failed to copy model artifact for {dataset_id}/{run_id}: {e}")

        if class_names is not None:
            try:
                self._atomic_write_json(run_path / "class_names.json", {"class_names": class_names})
            except Exception as e:
                self.logger.error(f"Failed to write class_names for {dataset_id}/{run_id}: {e}")

        best_val_accuracy = self._extract_best_accuracy(epoch_metrics)
        summary = {
            "dataset_id": dataset_id,
            "run_id": run_id,
            "task_type": task_type,
            "status": status,
            "best_val_accuracy": best_val_accuracy,
            "duration_seconds": float(duration_seconds),
            "failure_reason": failure_reason or "",
            "timestamp": datetime.now().isoformat(),
            "model": config.get("model", "unknown"),
        }
        self._atomic_write_json(run_path / "run_summary.json", summary)

        # Update dataset runs index.
        runs_idx = self._load_dataset_runs_index(dataset_id)
        runs_idx = [r for r in runs_idx if r.get("run_id") != run_id]
        runs_idx.append(summary)
        runs_idx.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
        self._save_dataset_runs_index(dataset_id, runs_idx)

        # Update global lightweight index.
        best_run = max(runs_idx, key=lambda r: float(r.get("best_val_accuracy", 0.0)))
        self.global_index[dataset_id] = {
            "best_accuracy": float(best_run.get("best_val_accuracy", 0.0)),
            "best_run_id": best_run.get("run_id"),
            "run_count": len(runs_idx),
            "last_trained": datetime.now().isoformat(),
        }
        self._save_global_index()

    def mark_run_started(
        self,
        dataset_id: str,
        run_id: str,
        task_type: str,
        config: Dict[str, Any],
        llm_reasoning: str = "",
    ) -> None:
        """
        Persist a lightweight "running" entry so the dashboard can show live progress
        before training completes (and before record_run() is called).
        """
        run_path = run_dir(dataset_id, run_id)
        run_path.mkdir(parents=True, exist_ok=True)
        try:
            self._atomic_write_json(run_path / "config.json", config)
            (run_path / "llm_reasoning.txt").write_text(llm_reasoning or "", encoding="utf-8")
            summary = {
                "dataset_id": dataset_id,
                "run_id": run_id,
                "task_type": task_type,
                "status": "running",
                "best_val_accuracy": 0.0,
                "duration_seconds": 0.0,
                "failure_reason": "",
                "timestamp": datetime.now().isoformat(),
                "model": config.get("model", "unknown"),
            }
            self._atomic_write_json(run_path / "run_summary.json", summary)
        except Exception as e:
            self.logger.error(f"Failed to mark run started {dataset_id}/{run_id}: {e}")
            return

        runs_idx = self._load_dataset_runs_index(dataset_id)
        runs_idx = [r for r in runs_idx if r.get("run_id") != run_id]
        runs_idx.append(summary)
        runs_idx.sort(key=lambda r: r.get("timestamp", ""), reverse=True)
        self._save_dataset_runs_index(dataset_id, runs_idx)

    # Backward-compatible method used by current dashboard/pipeline paths.
    def record_experiment(self, experiment_id, task_type, config, metrics, status="completed"):
        dataset_id = config.get("dataset_id", "unknown_dataset")
        llm_reasoning = config.get("reason", "")
        epoch_metrics = [
            {
                "epoch": 1,
                "train_loss": metrics.get("loss", 0.0),
                "val_loss": metrics.get("val_loss", 0.0),
                "val_accuracy": metrics.get("val_accuracy", 0.0),
                "timestamp": datetime.now().isoformat(),
            }
        ]
        self.record_run(
            dataset_id=dataset_id,
            run_id=experiment_id,
            task_type=task_type,
            config=config,
            epoch_metrics=epoch_metrics,
            llm_reasoning=llm_reasoning,
            status=status,
            duration_seconds=0.0,
            failure_reason=metrics.get("error", ""),
            model_artifact_path=None,
            class_names=config.get("class_names"),
        )

    def get_runs_for_dataset(self, dataset_id: str) -> List[Dict[str, Any]]:
        return self._load_dataset_runs_index(dataset_id)

    def get_run_detail(self, dataset_id: str, run_id: str) -> Optional[Dict[str, Any]]:
        path = run_dir(dataset_id, run_id)
        if not path.exists():
            return None
        raw_class_names = self._safe_read_json(path / "class_names.json", {})
        if isinstance(raw_class_names, dict):
            class_names = raw_class_names.get("class_names", [])
        elif isinstance(raw_class_names, list):
            class_names = raw_class_names
        else:
            class_names = []
        return {
            "config": self._safe_read_json(path / "config.json", {}),
            "metrics_per_epoch": self._safe_read_json(path / "metrics_per_epoch.json", []),
            "llm_reasoning": (path / "llm_reasoning.txt").read_text(encoding="utf-8")
            if (path / "llm_reasoning.txt").exists()
            else "",
            "run_summary": self._safe_read_json(path / "run_summary.json", {}),
            "class_names": class_names,
        }

    def get_best_run(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        runs = self._load_dataset_runs_index(dataset_id)
        if not runs:
            return None
        return max(runs, key=lambda r: float(r.get("best_val_accuracy", 0.0)))

    def delete_run(self, dataset_id: str, run_id: str) -> bool:
        try:
            target = run_dir(dataset_id, run_id)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            exp_dir = Path(EXPERIMENTS_DIR) / run_id
            if exp_dir.exists():
                shutil.rmtree(exp_dir, ignore_errors=True)
            runs = [r for r in self._load_dataset_runs_index(dataset_id) if r.get("run_id") != run_id]
            self._save_dataset_runs_index(dataset_id, runs)
            if runs:
                best = max(runs, key=lambda r: float(r.get("best_val_accuracy", 0.0)))
                self.global_index[dataset_id] = {
                    "best_accuracy": float(best.get("best_val_accuracy", 0.0)),
                    "best_run_id": best.get("run_id"),
                    "run_count": len(runs),
                    "last_trained": datetime.now().isoformat(),
                }
            elif dataset_id in self.global_index:
                del self.global_index[dataset_id]
            self._save_global_index()
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete run {dataset_id}/{run_id}: {e}")
            return False

    def delete_dataset(self, dataset_id: str) -> bool:
        """
        Delete all tracked runs and indices for a dataset.
        Dataset files under uploaded_datasets are deleted by DatasetUploader.
        """
        try:
            runs = self._load_dataset_runs_index(dataset_id)
            for r in runs:
                rid = r.get("run_id")
                if rid:
                    self.delete_run(dataset_id, rid)

            idx_path = self._dataset_index_path(dataset_id)
            if idx_path.exists():
                idx_path.unlink(missing_ok=True)

            if dataset_id in self.global_index:
                del self.global_index[dataset_id]
                self._save_global_index()
            return True
        except Exception as e:
            self.logger.error(f"Failed to delete dataset tracking for {dataset_id}: {e}")
            return False

    # Compatibility adapters used by dashboard.
    def get_experiment_history(self, task_type=None, limit=None):
        history: List[Dict[str, Any]] = []
        for dataset_id in self.global_index.keys():
            runs = self._load_dataset_runs_index(dataset_id)
            for r in runs:
                if task_type and r.get("task_type") != task_type:
                    continue
                detail = self.get_run_detail(dataset_id, r.get("run_id"))
                history.append(
                    {
                        "id": r.get("run_id"),
                        "timestamp": r.get("timestamp"),
                        "task_type": r.get("task_type"),
                        "status": r.get("status"),
                        "metrics": {
                            "val_accuracy": float(r.get("best_val_accuracy", 0.0))
                        },
                        "config": (detail or {}).get("config", {}),
                    }
                )
        history.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
        if limit:
            history = history[:limit]
        return history

    def get_best_experiment(self, task_type=None):
        hist = self.get_experiment_history(task_type=task_type, limit=None)
        if not hist:
            return None
        return max(hist, key=lambda e: e.get("metrics", {}).get("val_accuracy", 0.0))

    def get_summary(self):
        hist = self.get_experiment_history(limit=None)
        if not hist:
            return {
                "total_experiments": 0,
                "by_task_type": {},
                "by_status": {},
                "best_accuracy": 0,
                "best_experiment_id": None,
            }
        by_task = {}
        by_status = {}
        best = 0.0
        best_id = None
        for h in hist:
            by_task[h.get("task_type", "unknown")] = by_task.get(h.get("task_type", "unknown"), 0) + 1
            by_status[h.get("status", "unknown")] = by_status.get(h.get("status", "unknown"), 0) + 1
            acc = h.get("metrics", {}).get("val_accuracy", 0.0) or 0.0
            if acc > best:
                best = acc
                best_id = h.get("id")
        return {
            "total_experiments": len(hist),
            "by_task_type": by_task,
            "by_status": by_status,
            "best_accuracy": best,
            "best_experiment_id": best_id,
        }

    @property
    def results(self):
        return {"summary": self.get_summary()}

    def export_experiment(self, experiment_id):
        for dataset_id in self.global_index.keys():
            detail = self.get_run_detail(dataset_id, experiment_id)
            if detail:
                summary = detail.get("run_summary", {})
                return {
                    "id": experiment_id,
                    "timestamp": summary.get("timestamp"),
                    "task_type": summary.get("task_type"),
                    "status": summary.get("status"),
                    "metrics": {"val_accuracy": summary.get("best_val_accuracy", 0.0)},
                    "config": detail.get("config", {}),
                }
        return None


_tracker = None


def get_tracker():
    global _tracker
    if _tracker is None:
        _tracker = ExperimentTracker()
    return _tracker

