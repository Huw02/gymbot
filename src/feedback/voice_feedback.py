from __future__ import annotations
import queue
import threading
import time
from dataclasses import dataclass

from src.analysis.rule_engine import FormIssue

_SEVERITY_RANK = {"danger": 3, "warning": 2, "info": 1}


@dataclass
class _Cue:
    message: str
    severity: str
    timestamp: float


class VoiceFeedback:
    def __init__(self, settings: dict):
        fb = settings.get("feedback", {})
        self._enabled: bool = fb.get("voice_enabled", True)
        self._cooldown: float = fb.get("voice_cooldown_seconds", 5.0)
        self._engine_name: str = fb.get("tts_engine", "pyttsx3")
        self._language: str = fb.get("language", "en")
        self._expiry: float = 10.0

        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._last_spoken: float = 0.0
        self._speaking = False

        self._engine = None
        if self._enabled:
            self._engine = self._init_engine()
            thread = threading.Thread(target=self._worker, daemon=True)
            thread.start()

    def _init_engine(self):
        if self._engine_name == "pyttsx3":
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", 160)
                return engine
            except Exception:
                return None
        return None

    def queue(self, issues: list[FormIssue]):
        if not self._enabled or not self._engine:
            return
        if not issues:
            return
        top = max(issues, key=lambda i: _SEVERITY_RANK.get(i.severity, 0))
        priority = -_SEVERITY_RANK.get(top.severity, 0)
        self._queue.put((priority, time.time(), _Cue(
            message=top.feedback,
            severity=top.severity,
            timestamp=time.time(),
        )))

    def _worker(self):
        while True:
            try:
                _, _, cue = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            now = time.time()
            if now - cue.timestamp > self._expiry:
                continue
            if self._speaking or (now - self._last_spoken < self._cooldown):
                continue

            self._speaking = True
            try:
                self._engine.say(cue.message)
                self._engine.runAndWait()
                self._last_spoken = time.time()
            except Exception:
                pass
            finally:
                self._speaking = False

    def stop(self):
        self._enabled = False
