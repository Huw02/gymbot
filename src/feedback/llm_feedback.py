from __future__ import annotations
import json
import urllib.request
from src.analysis.rule_engine import FormIssue


class LLMFeedback:
    """Optional Ollama-backed natural language coaching cues."""

    def __init__(self, model: str = "qwen2.5:3b", base_url: str = "http://localhost:11434"):
        self._model = model
        self._url = f"{base_url}/api/generate"
        self._available = self._check_available()

    def _check_available(self) -> bool:
        try:
            req = urllib.request.urlopen(self._url.replace("/api/generate", "/api/tags"), timeout=1)
            return req.status == 200
        except Exception:
            return False

    def is_available(self) -> bool:
        return self._available

    def generate_cue(self, exercise: str, issues: list[FormIssue]) -> str | None:
        if not self._available or not issues:
            return None

        issue_text = "; ".join(
            f"{i.rule_name} ({i.severity}): {i.feedback}" for i in issues
        )
        prompt = (
            f"You are a personal trainer coaching someone doing {exercise}. "
            f"The following form issues were detected: {issue_text}. "
            "Give a single, short, encouraging coaching cue (max 15 words) to fix the most important issue."
        )

        payload = json.dumps({
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 40},
        }).encode()

        try:
            req = urllib.request.Request(
                self._url, data=payload,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read())
                return data.get("response", "").strip()
        except Exception:
            return None
