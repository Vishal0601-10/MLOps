from unittest.mock import MagicMock

from metric_watchdog import MetricWatchdog


def test_watchdog_nan_loss():
    wd = MetricWatchdog(run_id="r1", dataset_id="d1", config={})
    # Store mock in _model for testing (to avoid read-only property issue)
    wd._model = MagicMock(stop_training=False)
    wd.on_epoch_end(2, {"loss": float("nan"), "val_loss": 0.2, "val_accuracy": 0.1})
    assert wd.failed
    assert wd.failure_reason == "nan_loss"


def test_watchdog_plateau():
    wd = MetricWatchdog(run_id="r2", dataset_id="d2", config={}, patience=5, min_delta=0.01)
    wd._model = MagicMock(stop_training=False)
    # First epoch has improvement, then 5 more without improvement to trigger plateau
    wd.on_epoch_end(0, {"loss": 0.5, "val_loss": 0.4, "val_accuracy": 0.6})
    for i in range(1, 7):
        wd.on_epoch_end(i, {"loss": 0.5, "val_loss": 0.4, "val_accuracy": 0.5})
    assert wd.failed
    assert wd.failure_reason == "plateau"


def test_watchdog_normal_training():
    wd = MetricWatchdog(run_id="r3", dataset_id="d3", config={})
    wd._model = MagicMock(stop_training=False)
    for i in range(5):
        wd.on_epoch_end(i, {"loss": 1.0 - i * 0.1, "val_loss": 1.0 - i * 0.08, "val_accuracy": 0.5 + i * 0.05})
    assert not wd.failed

