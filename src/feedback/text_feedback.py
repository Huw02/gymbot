from __future__ import annotations
import time
from src.analysis.rule_engine import FormIssue

_SEVERITY_RANK = {"danger": 3, "warning": 2, "info": 1}


class TextFeedback:
    def __init__(self, display_seconds: float = 5.0):
        self.current_message: str = ""
        self.current_severity: str = "good"
        self.current_rule: str = ""
        self._display_seconds = display_seconds
        self._expires_at: float = 0.0

    def update(self, issues: list[FormIssue]):
        if not issues:
            self.clear()
            return
        top = max(issues, key=lambda i: _SEVERITY_RANK.get(i.severity, 0))
        self.current_message = top.feedback
        self.current_severity = top.severity
        self.current_rule = top.rule_name
        self._expires_at = time.time() + self._display_seconds

    def tick(self):
        """Call once per frame — clears message when display time expires."""
        if self.current_message and time.time() > self._expires_at:
            self.clear()

    def clear(self):
        self.current_message = ""
        self.current_severity = "good"
        self.current_rule = ""
        self._expires_at = 0.0
