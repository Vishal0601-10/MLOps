from unittest.mock import patch

from llm_replanner import LLMReplanner


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._p


def test_replanner_valid_json():
    rp = LLMReplanner()
    payload = {"response": '{"model":"MobileNetV2","learning_rate":0.001,"batch_size":32,"epochs":10,"fine_tune_layers":5,"reason":"ok"}'}
    with patch("llm_replanner.requests.post", return_value=_Resp(payload)):
        cfg = rp.replan({}, "plateau", [], {})
    assert "model" in cfg


def test_replanner_invalid_json_fallback():
    rp = LLMReplanner()
    with patch("llm_replanner.requests.post", return_value=_Resp({"response": "not-json"})):
        cfg = rp.replan({"learning_rate": 0.01}, "nan_loss", [], {})
    assert isinstance(cfg, dict)


def test_replanner_clamp():
    rp = LLMReplanner()
    payload = {"response": '{"model":"x","learning_rate":99,"batch_size":32,"epochs":10,"fine_tune_layers":5,"reason":"ok"}'}
    with patch("llm_replanner.requests.post", return_value=_Resp(payload)):
        cfg = rp.replan({}, "plateau", [], {})
    assert cfg["learning_rate"] <= 0.1
