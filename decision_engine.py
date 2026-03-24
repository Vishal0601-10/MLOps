from typing import Any, Dict, List, Optional

from logger import get_logger
from llm_model_selector import generate_training_configs


logger = get_logger()


def generate_training_plan(
    metadata: Dict[str, Any],
    task_type: str,
    fallback_configs: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    High-level decision engine entrypoint.

    Delegates to the LLM-based model selector (Ollama) and provides
    a single place to plug in future AutoML logic.
    """
    return generate_training_configs(
        metadata=metadata,
        task_type=task_type,
        max_models=5,
        logger_override=logger,
        fallback_configs=fallback_configs,
    )

