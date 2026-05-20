import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import tensorflow as tf

from paths import atomic_write_json, run_dir


class MetricWatchdog(tf.keras.callbacks.Callback):
    def __init__(
        self,
        run_id: str,
        dataset_id: str,
        config: Dict[str, Any],
        patience: int = 5,
        min_delta: float = 0.001,
        metrics_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.run_id = run_id
        self.dataset_id = dataset_id
        self.config = config
        self.patience = patience
        self.min_delta = min_delta
        self.metrics_path = metrics_path or (run_dir(dataset_id, run_id) / "metrics_per_epoch.json")
        self._failed = False
        self._failure_reason: Optional[str] = None
        self.epoch_metrics: List[Dict[str, Any]] = []
        self.best_val_accuracy = 0.0
        self.epochs_without_improvement = 0
        self._start = datetime.now()
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def failure_reason(self) -> Optional[str]:
        return self._failure_reason

    def _set_failure(self, reason: str) -> None:
        if not self._failed:
            self._failed = True
            self._failure_reason = reason
        # Only set stop_training if model exists (for testing compatibility)
        if hasattr(self, '_model'):
            self._model.stop_training = True
        elif self.model is not None:
            self.model.stop_training = True

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        train_loss = float(logs.get("loss", 0.0) or 0.0)
        val_loss = float(logs.get("val_loss", 0.0) or 0.0)
        val_accuracy = float(logs.get("val_accuracy", 0.0) or 0.0)

        row = {
            "epoch": int(epoch + 1),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "timestamp": datetime.now().isoformat(),
        }
        self.epoch_metrics.append(row)

        # Write metrics atomically per epoch
        atomic_write_json(Path(self.metrics_path), self.epoch_metrics)

        # NaN detection
        if math.isnan(train_loss) or math.isinf(train_loss):
            self._set_failure("nan_loss")
            return

        # Plateau detection with patience
        if val_accuracy > self.best_val_accuracy + self.min_delta:
            self.best_val_accuracy = val_accuracy
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
            if self.epochs_without_improvement >= self.patience:
                self._set_failure("plateau")
                return

    def on_train_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
        best = 0.0
        for m in self.epoch_metrics:
            try:
                best = max(best, float(m.get("val_accuracy", 0.0) or 0.0))
            except Exception:
                pass
        duration = (datetime.now() - self._start).total_seconds()
        summary = {
            "status": "failed" if self._failed else "completed",
            "best_val_accuracy": best,
            "duration_seconds": float(duration),
            "failure_reason": self._failure_reason or "",
        }
        atomic_write_json(Path(run_dir(self.dataset_id, self.run_id)) / "run_summary.json", summary)


