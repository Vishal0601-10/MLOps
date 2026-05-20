"""Structured logging helpers for AutoVision."""

import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, Optional, Tuple

from paths import LOGS_DIR, dataset_logs_dir, ensure_base_dirs


class DatasetFormatter(logging.Formatter):
    """Formatter including dataset id in every log line."""

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "dataset_id"):
            record.dataset_id = "-"
        return super().format(record)


_LOGGER_CACHE: Dict[Tuple[str, str], logging.Logger] = {}


def _build_handler(path: Path, formatter: logging.Formatter) -> RotatingFileHandler:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        filename=str(path),
        maxBytes=10 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setLevel(logging.INFO)
    handler.setFormatter(formatter)
    return handler


def get_logger(name: str = "autovision", dataset_id: Optional[str] = None) -> logging.Logger:
    """Get a logger that writes global and optional dataset logs."""
    ensure_base_dirs()
    cache_key = (name, dataset_id or "-")
    if cache_key in _LOGGER_CACHE:
        return _LOGGER_CACHE[cache_key]

    logger_name = f"{name}:{dataset_id}" if dataset_id else name
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    fmt = DatasetFormatter("%(asctime)s | %(levelname)s | %(dataset_id)s | %(name)s | %(message)s")
    logger.addHandler(_build_handler(LOGS_DIR / "autovision.log", fmt))

    if dataset_id:
        logger.addHandler(_build_handler(dataset_logs_dir(dataset_id) / "training.log", fmt))

    class DatasetFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.dataset_id = dataset_id or "-"
            return True

    logger.addFilter(DatasetFilter())
    _LOGGER_CACHE[cache_key] = logger
    return logger


def setup_logging(experiment_id=None):
    """Backward compatible wrapper."""
    return get_logger("autovision", dataset_id=experiment_id)


class LogTracker:
    """In-memory event tracker for compact run summaries."""

    def __init__(self, experiment_id):
        self.experiment_id = experiment_id
        self.start_time = datetime.now()
        self.events = []
        self.logger = get_logger(dataset_id=experiment_id)

    def log_event(self, event_type, details):
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "details": details,
        }
        self.events.append(event)
        self.logger.info(f"[{event_type}] {details}")

    def get_summary(self):
        duration = (datetime.now() - self.start_time).total_seconds()
        return {
            "experiment_id": self.experiment_id,
            "start_time": self.start_time.isoformat(),
            "duration_seconds": duration,
            "total_events": len(self.events),
            "events": self.events,
        }
