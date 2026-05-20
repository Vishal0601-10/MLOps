import json
from typing import Any, Dict, List

import requests

from logger import get_logger


logger = get_logger()


class LLMReplanner:
    def __init__(self, model: str = "deepseek-coder", url: str = "http://localhost:11434/api/generate") -> None:
        self.model = model
        self.url = url

    def _clamp(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        lr = float(cfg.get("learning_rate", 1e-3))
        bs = int(cfg.get("batch_size", 32))
        ep = int(cfg.get("epochs", 20))
        ft = int(cfg.get("fine_tune_layers", 10))
        cfg["learning_rate"] = max(1e-5, min(1e-1, lr))
        cfg["batch_size"] = max(8, min(128, bs))
        cfg["epochs"] = max(5, min(100, ep))
        cfg["fine_tune_layers"] = max(0, min(50, ft))
        cfg.setdefault("model", "MobileNetV2")
        cfg.setdefault("reason", "Replanned after failed run.")
        return cfg

    def _get_fallback_config(self, task_type: str = "image_classification") -> Dict[str, Any]:
        """Return a sensible default config."""
        return {
            "model": "MobileNetV2",
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 10,
            "fine_tune_layers": 10,
            "reason": "Fallback config (LLM failed)"
        }

    def replan(
        self,
        original_config: Dict[str, Any],
        failure_reason: str,
        epoch_metrics: List[Dict[str, Any]],
        dataset_stats: Dict[str, Any],
    ) -> Dict[str, Any]:
        prompt = f"""
You are an ML engineer debugging a failed training run.

Original config: {json.dumps(original_config)}
Failure reason: {failure_reason}
Epoch metrics (last 5): {json.dumps(epoch_metrics[-5:])}
Dataset: {json.dumps(dataset_stats)}

Rules:
- If failure_reason is "nan_loss": reduce learning_rate by 10x, add gradient clipping
- If failure_reason is "overfitting": reduce epochs, add dropout, reduce fine_tune_layers
- If failure_reason is "plateau": try different model architecture or increase learning_rate

Respond ONLY with a single valid JSON object (not an array) with keys:
model, learning_rate, batch_size, epochs, fine_tune_layers, reason
Do not include any explanation outside the JSON.
"""
        try:
            resp = requests.post(
                self.url,
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=120,
            )
            resp.raise_for_status()
            text = (resp.json() or {}).get("response", "").strip()
            cfg = json.loads(text)
            if not isinstance(cfg, dict):
                raise ValueError("Replanner did not return a JSON object")
            return self._clamp(cfg)
        except json.JSONDecodeError as e:
            logger.warning(f"LLM returned invalid JSON: {e}, using fallback config")
            fallback = self._get_fallback_config()
            return self._clamp(fallback)
        except Exception as e:
            logger.error(f"LLM replanning failed, using rule-based fallback: {e}")
            fallback = dict(original_config)
            fr = (failure_reason or "").lower()
            if fr == "nan_loss":
                fallback["learning_rate"] = float(fallback.get("learning_rate", 1e-3)) * 0.1
                fallback["gradient_clipnorm"] = 1.0
            elif fr == "overfitting":
                fallback["epochs"] = max(5, int(float(fallback.get("epochs", 20)) * 0.6))
                fallback["dropout"] = min(0.6, float(fallback.get("dropout", 0.2)) + 0.1)
                fallback["fine_tune_layers"] = max(0, int(fallback.get("fine_tune_layers", 10)) - 5)
            elif fr == "plateau":
                fallback["learning_rate"] = min(
                    1e-1, float(fallback.get("learning_rate", 1e-3)) * 1.5
                )
            fallback["reason"] = f"Rule-based replan after {failure_reason}"
            return self._clamp(fallback)


