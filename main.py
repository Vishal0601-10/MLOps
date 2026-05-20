"""
Legacy demo entrypoint.

The supported orchestrator is `auto_train_pipeline.train_with_dataset()`.
This script is kept as a thin wrapper for developer convenience.
"""

from __future__ import annotations

import sys

from auto_train_pipeline import train_with_dataset
from logger import get_logger


def main(argv: list[str]) -> int:
    logger = get_logger("main")
    if len(argv) < 2:
        logger.info("Usage: python main.py <dataset_id>")
        return 2
    dataset_id = argv[1]
    out = train_with_dataset(dataset_id, auto_train_enabled=True, max_retries=2)
    logger.info(str(out))
    return 0 if out.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
