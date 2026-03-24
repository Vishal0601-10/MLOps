import logging
import os
from datetime import datetime
from pathlib import Path


def setup_logging(experiment_id=None):
    logs_dir = "logs"
    os.makedirs(logs_dir, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("autovision")
    logger.setLevel(logging.DEBUG)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Create formatters
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
    )
    
    # Console handler (INFO level)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)
    
    # Main log file handler (DEBUG level)
    main_log_path = os.path.join(logs_dir, "autovision.log")
    file_handler = logging.FileHandler(main_log_path, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)
    
    # Experiment-specific log handler (if experiment_id provided)
    if experiment_id:
        exp_log_path = os.path.join(logs_dir, f"experiment_{experiment_id}.log")
        exp_handler = logging.FileHandler(exp_log_path, mode='w')
        exp_handler.setLevel(logging.DEBUG)
        exp_handler.setFormatter(detailed_formatter)
        logger.addHandler(exp_handler)
    
    return logger


def get_logger():
    if not logging.getLogger("autovision").handlers:
        return setup_logging()
    return logging.getLogger("autovision")


class LogTracker:
    def __init__(self, experiment_id):
        self.experiment_id = experiment_id
        self.start_time = datetime.now()
        self.events = []
        self.logger = get_logger()
    
    def log_event(self, event_type, details):
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "details": details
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
            "events": self.events
        }
