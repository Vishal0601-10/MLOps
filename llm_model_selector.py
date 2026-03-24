import json
from typing import Any, Dict, List, Optional

import requests

from logger import get_logger


logger = get_logger()

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "deepseek-coder"
DEFAULT_MAX_MODELS = 5


def _build_prompt(metadata: Dict[str, Any], task_type: str, max_models: int) -> str:
    """
    Build an instruction prompt for the local LLM.

    The LLM is asked to behave like a machine learning architect and return
    ONLY a JSON array of model configs (no prose).
    """
    return f"""
You are an expert deep learning architect helping an AutoML system called AutoVision.

Your job is to choose DEEP LEARNING model architectures and hyperparameters only.
Do NOT describe any training code or data loading logic.

Return ONLY a valid JSON array, nothing else. No backticks, no prose, no comments.

Current task type: {task_type}

Dataset metadata (JSON):
{json.dumps(metadata, indent=2)}

Requirements:
- Recommend between 3 and {max_models} configurations.
- Only use deep learning models that are standard for this task.
- Prefer architectures that are practical for a single-GPU or CPU-only machine.
- Each configuration must include a short "reason" field explaining WHY it is a good choice.

For IMAGE CLASSIFICATION, you may choose from models like:
MobileNetV2, MobileNetV3, EfficientNetB0/B2, ResNet50/101,
DenseNet121/169, InceptionV3, VGG16/19, XceptionV1, NASNetMobile, NASNetLarge.

Expected JSON format (array of objects):
[
  {{
    "model": "MobileNetV3",
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 15,
    "fine_tune_layers": 20,
    "reason": "efficient architecture for medium dataset"
  }},
  {{
    "model": "EfficientNetB0",
    "learning_rate": 0.0003,
    "batch_size": 32,
    "epochs": 20,
    "fine_tune_layers": 30,
    "reason": "better feature extraction for complex images"
  }}
]

Rules:
- Return ONLY the JSON array, with double quotes, no trailing commas.
- learning_rate must be a positive float.
- batch_size, epochs, fine_tune_layers must be positive integers.
- Do NOT include any text before or after the JSON.
"""


def _call_ollama(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Call the local Ollama HTTP API and return the raw text response."""
    logger.info("Calling Ollama model selector...")
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()

    # Ollama "generate" API returns text in 'response'
    content = data.get("response", "")
    return content.strip()


def _parse_and_validate_configs(
    raw_text: str,
    max_models: int,
) -> List[Dict[str, Any]]:
    """
    Parse the LLM output, enforce JSON and shape constraints,
    and return a cleaned list of configs.
    """
    try:
        configs = json.loads(raw_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM response as JSON: {e}")
        raise

    if not isinstance(configs, list):
        raise ValueError("LLM response is not a JSON array")

    cleaned: List[Dict[str, Any]] = []
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        if "model" not in cfg:
            continue

        # Basic type coercions / defaults
        cfg.setdefault("learning_rate", 0.001)
        cfg.setdefault("batch_size", 32)
        cfg.setdefault("epochs", 10)
        cfg.setdefault("fine_tune_layers", 0)
        cfg.setdefault("reason", "no reason provided by LLM")

        cleaned.append(cfg)
        if len(cleaned) >= max_models:
            break

    if not cleaned:
        raise ValueError("LLM returned no usable model configurations")

    return cleaned


def generate_training_configs(
    metadata: Dict[str, Any],
    task_type: str,
    max_models: int = DEFAULT_MAX_MODELS,
    logger_override=None,
    fallback_configs: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Main entry point: use a local Ollama LLM to propose model configs.

    If the LLM call or parsing fails, fall back to the provided configs.
    """
    log = logger_override or logger
    normalized_task = (task_type or "").strip().lower()

    try:
        prompt = _build_prompt(metadata, normalized_task, max_models)
        raw_text = _call_ollama(prompt)
        configs = _parse_and_validate_configs(raw_text, max_models)

        # Reasoning log
        log.info("Recommended models by LLM:")
        for cfg in configs:
            log.info(
                f"  - {cfg.get('model')}: {cfg.get('reason', 'no reason provided')}"
            )

        return configs

    except Exception as e:
        log.error(f"LLM model selection failed, using fallback configs: {e}")

        if fallback_configs:
            # Optionally clamp fallback list
            return list(fallback_configs)[:max_models]

        # Hard-coded minimal fallback for image classification
        if normalized_task in {"image_classification", "image_classification_split"}:
            return [
                {
                    "model": "MobileNetV2",
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "epochs": 15,
                    "fine_tune_layers": 20,
                    "reason": "fallback config: fast baseline CNN",
                },
                {
                    "model": "EfficientNetB0",
                    "learning_rate": 0.0005,
                    "batch_size": 32,
                    "epochs": 20,
                    "fine_tune_layers": 30,
                    "reason": "fallback config: stronger but still efficient",
                },
            ]

        # Generic final fallback
        return [
            {
                "model": "BaselineDL",
                "learning_rate": 0.001,
                "batch_size": 32,
                "epochs": 10,
                "fine_tune_layers": 0,
                "reason": "generic fallback configuration",
            }
        ]

