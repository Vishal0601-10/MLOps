"""
Shared types and exceptions for AutoVision.

This module intentionally contains only lightweight objects to avoid circular imports
between the API, dashboard, pipeline, trackers, and trainers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


class AutoVisionError(Exception):
    """Base exception for domain errors."""


class PreprocessingError(AutoVisionError):
    """Raised when dataset preprocessing cannot produce a trainable dataset."""


@dataclass
class TrainingFailure(AutoVisionError):
    """
    Structured training failure used by the retry + replanning loop.
    """

    reason: str
    epoch_metrics: list[dict[str, Any]]
    message: str = ""

    def __str__(self) -> str:
        base = self.message or "Training failed"
        return f"{base} (reason={self.reason})"

