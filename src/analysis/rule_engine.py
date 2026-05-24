from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from src.analysis.rep_counter import RepData


_SEVERITY_RANK = {"danger": 3, "warning": 2, "info": 1}


@dataclass
class FormIssue:
    rule_name: str
    severity: str
    feedback: str
    angle_name: str
    actual_value: float
    threshold: float
    phase: str | None = None


def evaluate(rep: RepData, exercise_config: dict, language: str = "en") -> list[FormIssue]:
    rules = exercise_config.get("form_rules", {})
    issues: list[FormIssue] = []

    for rule_name, rule in rules.items():
        detection = rule.get("detection_method", "threshold")

        if detection == "ml_only":
            continue

        if detection == "threshold" or detection is None:
            issue = _check_threshold(rule_name, rule, rep, language)
            if issue:
                issues.append(issue)

        elif detection == "rate_comparison":
            issue = _check_rate_comparison(rule_name, rule, rep, language)
            if issue:
                issues.append(issue)

    issues.sort(key=lambda i: _SEVERITY_RANK.get(i.severity, 0), reverse=True)
    return issues


def _feedback_text(rule: dict, language: str) -> str:
    if language == "da":
        return rule.get("feedback_da") or rule.get("feedback", "")
    return rule.get("feedback", "")


def _check_threshold(
    rule_name: str, rule: dict, rep: RepData, language: str
) -> FormIssue | None:
    angle_name = rule.get("angle")
    if not angle_name:
        return None

    threshold = rule.get("threshold")
    if threshold is None:
        return None

    direction = rule.get("direction", "below")
    at_phase = rule.get("at_phase")
    seq = rep.angle_sequences.get(angle_name, [])

    if not seq:
        return None

    value = _phase_value(seq, at_phase, direction)
    triggered = (
        (direction == "below" and value < threshold) or
        (direction == "above" and value > threshold)
    )

    if triggered:
        return FormIssue(
            rule_name=rule_name,
            severity=rule.get("severity", "info"),
            feedback=_feedback_text(rule, language),
            angle_name=angle_name,
            actual_value=value,
            threshold=threshold,
            phase=at_phase,
        )
    return None


def _phase_value(seq: list[float], at_phase: str | None, direction: str) -> float:
    if at_phase == "bottom":
        return float(np.min(seq))
    if at_phase == "top":
        return float(np.max(seq))
    # For general checks use the extremum that would violate the rule
    return float(np.min(seq)) if direction == "below" else float(np.max(seq))


def _check_rate_comparison(
    rule_name: str, rule: dict, rep: RepData, language: str
) -> FormIssue | None:
    compare = rule.get("compare", [])
    if len(compare) < 2:
        return None

    angle_a, angle_b = compare[0], compare[1]
    seq_a = rep.angle_sequences.get(angle_a.replace("_rate", ""), [])
    seq_b = rep.angle_sequences.get(angle_b.replace("_rate", ""), [])

    if len(seq_a) < 4 or len(seq_b) < 4:
        return None

    first_third = max(1, len(seq_a) // 3)
    rate_a = abs(seq_a[first_third] - seq_a[0])
    rate_b = abs(seq_b[first_third] - seq_b[0])

    if rate_b < 1e-3:
        return None

    if rate_a > rate_b * 1.5:
        return FormIssue(
            rule_name=rule_name,
            severity=rule.get("severity", "warning"),
            feedback=_feedback_text(rule, language),
            angle_name=angle_a,
            actual_value=rate_a,
            threshold=rate_b * 1.5,
            phase=None,
        )
    return None


def merge_issues(
    rule_issues: list[FormIssue],
    ml_label: str | None,
    ml_confidence: float,
    exercise_config: dict,
    language: str = "en",
    confidence_threshold: float = 0.7,
) -> list[FormIssue]:
    if ml_label is None or ml_label == "good" or ml_confidence < confidence_threshold:
        return rule_issues

    # Check if the ML label already has a matching rule
    rule_names = {i.rule_name for i in rule_issues}
    if ml_label in rule_names:
        return rule_issues

    # Synthesize an issue from the ML prediction using YAML rule text if available
    rules = exercise_config.get("form_rules", {})
    rule = rules.get(ml_label, {})
    feedback = _feedback_text(rule, language) or f"Form issue detected: {ml_label.replace('_', ' ')}"

    synthetic = FormIssue(
        rule_name=ml_label,
        severity=rule.get("severity", "warning"),
        feedback=feedback,
        angle_name="",
        actual_value=ml_confidence,
        threshold=confidence_threshold,
        phase=None,
    )
    combined = rule_issues + [synthetic]
    combined.sort(key=lambda i: _SEVERITY_RANK.get(i.severity, 0), reverse=True)
    return combined
