import json
import os
import re
from typing import Any, Dict, List, Optional

import requests

from logger import get_logger


logger = get_logger()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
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
- Recommend exactly {max_models} configurations.
- Return configurations in best-first order (ranked).
- Only use deep learning models that are standard for this task.
- Prefer architectures that are practical for a single-GPU or CPU-only machine, unless dataset is large.
- Each configuration must include a short "reason" field explaining WHY it is a good choice.
- Use ONLY the following image backbones when task is image_classification:
  MobileNetV2, MobileNetV3Small, MobileNetV3Large,
  EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3,
  EfficientNetV2S, EfficientNetV2M,
  ResNet50, ResNet101,
  VGG16,
  InceptionV3,
  Xception,
  DenseNet121,
  NASNetMobile,
  ConvNeXtTiny, ConvNeXtSmall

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


def _extract_json_array(raw_text: str) -> str:
    """
    If the LLM returns extra text, extract the first JSON array substring.
    """
    raw_text = (raw_text or "").strip()
    if raw_text.startswith("[") and raw_text.endswith("]"):
        return raw_text
    m = re.search(r"\[[\s\S]*\]", raw_text)
    if not m:
        raise json.JSONDecodeError("No JSON array found", raw_text, 0)
    return m.group(0)


def _parse_and_validate_configs(
    raw_text: str,
    max_models: int,
) -> List[Dict[str, Any]]:
    """
    Parse the LLM output, enforce JSON and shape constraints,
    and return a cleaned list of configs.
    """
    try:
        configs = json.loads(_extract_json_array(raw_text))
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
        try:
            cfg["learning_rate"] = float(cfg.get("learning_rate", 0.001))
        except Exception:
            cfg["learning_rate"] = 0.001
        try:
            cfg["batch_size"] = int(cfg.get("batch_size", 32))
        except Exception:
            cfg["batch_size"] = 32
        try:
            cfg["epochs"] = int(cfg.get("epochs", 10))
        except Exception:
            cfg["epochs"] = 10
        try:
            cfg["fine_tune_layers"] = int(cfg.get("fine_tune_layers", 0))
        except Exception:
            cfg["fine_tune_layers"] = 0
        cfg.setdefault("reason", "no reason provided by LLM")

        # Clamp into safe ranges so LLM can't blow up training.
        cfg["learning_rate"] = max(1e-6, min(1e-1, float(cfg["learning_rate"])))
        cfg["batch_size"] = max(8, min(128, int(cfg["batch_size"])))
        cfg["epochs"] = max(3, min(100, int(cfg["epochs"])))
        cfg["fine_tune_layers"] = max(0, min(50, int(cfg["fine_tune_layers"])))

        cleaned.append(cfg)
        if len(cleaned) >= max_models:
            break

    if not cleaned:
        raise ValueError("LLM returned no usable model configurations")

    # Ensure uniqueness by model name.
    out: List[Dict[str, Any]] = []
    seen = set()
    for c in cleaned:
        m = str(c.get("model", "")).strip()
        if not m or m in seen:
            continue
        seen.add(m)
        out.append(c)
        if len(out) >= max_models:
            break
    if len(out) < max_models:
        raise ValueError("LLM returned insufficient unique model configs")

    return out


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
        raw_text = _call_ollama(prompt, model=os.getenv("OLLAMA_MODEL", DEFAULT_MODEL))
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

