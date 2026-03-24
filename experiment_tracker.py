import json
import os
from datetime import datetime
from pathlib import Path

from logger import get_logger


class ExperimentTracker:
    def __init__(self):
        self.logger = get_logger()
        # Store all experiment metadata and summary in a single JSON file
        self.results_file = os.path.join("experiments", "results.json")
        self.results = self._load_results()

    def _load_results(self):
        try:
            if os.path.exists(self.results_file):
                with open(self.results_file, "r") as f:
                    data = json.load(f)
                    # Ensure required keys exist
                    if "experiments" not in data:
                        data["experiments"] = []
                    if "summary" not in data:
                        data["summary"] = {}
                    return data
        except Exception as e:
            get_logger().warning(f"Could not load results file: {e}")

        return {"experiments": [], "summary": {}}

    def _save_results(self):
        try:
            os.makedirs(os.path.dirname(self.results_file), exist_ok=True)
            with open(self.results_file, "w") as f:
                json.dump(self.results, f, indent=2)
            self.logger.debug("Results saved to file")
        except Exception as e:
            self.logger.error(f"Failed to save results: {e}")

    def record_experiment(self, experiment_id, task_type, config, metrics, status="completed"):
        experiment = {
            "id": experiment_id,
            "timestamp": datetime.now().isoformat(),
            "task_type": task_type,
            "config": config,
            "metrics": metrics,
            "status": status,
        }

        self.results["experiments"].append(experiment)
        self._update_summary()
        self._save_results()

        self.logger.info(f"Experiment {experiment_id} recorded with metrics: {metrics}")

    def _update_summary(self):
        if not self.results["experiments"]:
            self.results["summary"] = {}
            return

        experiments = self.results["experiments"]

        summary = {
            "total_experiments": len(experiments),
            "by_task_type": {},
            "by_status": {},
            "best_accuracy": 0,
            "best_experiment_id": None,
        }

        for exp in experiments:
            task = exp.get("task_type", "unknown")
            status = exp.get("status", "unknown")

            summary["by_task_type"][task] = summary["by_task_type"].get(task, 0) + 1
            summary["by_status"][status] = summary["by_status"].get(status, 0) + 1

            metrics = exp.get("metrics", {}) or {}
            if "val_accuracy" in metrics:
                acc = metrics["val_accuracy"]
                if acc > summary["best_accuracy"]:
                    summary["best_accuracy"] = acc
                    summary["best_experiment_id"] = exp["id"]

        self.results["summary"] = summary

    def get_best_experiment(self, task_type=None):
        experiments = self.results["experiments"]

        if task_type:
            experiments = [e for e in experiments if e.get("task_type") == task_type]

        if not experiments:
            return None

        return max(
            experiments,
            key=lambda e: e.get("metrics", {}).get("val_accuracy", 0),
        )

    def get_experiment_history(self, task_type=None, limit=None):
        experiments = self.results["experiments"]

        if task_type:
            experiments = [e for e in experiments if e.get("task_type") == task_type]

        experiments = sorted(
            experiments,
            key=lambda e: e.get("timestamp", ""),
            reverse=True,
        )

        if limit:
            experiments = experiments[:limit]

        return experiments

    def get_summary(self):
        return self.results.get("summary", {})

    def export_experiment(self, experiment_id):
        for exp in self.results["experiments"]:
            if exp["id"] == experiment_id:
                return exp
        return None


_tracker = None


def get_tracker():
    global _tracker
    if _tracker is None:
        _tracker = ExperimentTracker()
    return _tracker

