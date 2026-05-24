import pytest
from src.analysis.rep_counter import RepData
from src.analysis.rule_engine import evaluate, merge_issues, FormIssue

_SQUAT_CFG = {
    "form_rules": {
        "depth": {
            "angle": "hip_angle",
            "threshold": 90,
            "direction": "below",
            "severity": "warning",
            "feedback": "Go deeper",
        },
        "forward_lean": {
            "angle": "back_angle",
            "threshold": 45,
            "direction": "below",
            "severity": "warning",
            "feedback": "Keep chest up",
        },
        "lockout": {
            "angle": "knee_angle",
            "threshold": 170,
            "direction": "above",
            "at_phase": "top",
            "severity": "info",
            "feedback": "Fully extend at the top",
        },
        "knee_valgus": {
            "detection_method": "ml_only",
            "severity": "danger",
            "feedback": "Knees caving in",
        },
    }
}


def _make_rep(**angle_sequences) -> RepData:
    return RepData(
        rep_number=1,
        frame_start=0,
        frame_end=20,
        angle_sequences=angle_sequences,
    )


def test_no_issues_for_good_form():
    rep = _make_rep(
        hip_angle=list(range(95, 170, 5)),   # min = 95, above threshold of 90
        back_angle=list(range(50, 70, 2)),    # min = 50, above threshold of 45
        knee_angle=list(range(80, 175, 5)),   # max = 174, above threshold of 170
    )
    issues = evaluate(rep, _SQUAT_CFG)
    assert issues == []


def test_depth_issue_detected():
    rep = _make_rep(
        hip_angle=[100, 95, 85, 95, 100],  # min = 85, below threshold 90
        back_angle=[50, 55, 60],
        knee_angle=[160, 90, 160],
    )
    issues = evaluate(rep, _SQUAT_CFG)
    names = [i.rule_name for i in issues]
    assert "depth" in names


def test_forward_lean_detected():
    rep = _make_rep(
        hip_angle=[95, 100],
        back_angle=[50, 40, 35],  # min = 35, below threshold 45
        knee_angle=[160, 90, 160],
    )
    issues = evaluate(rep, _SQUAT_CFG)
    names = [i.rule_name for i in issues]
    assert "forward_lean" in names


def test_ml_only_rules_skipped():
    rep = _make_rep(
        hip_angle=[95], back_angle=[50], knee_angle=[160]
    )
    issues = evaluate(rep, _SQUAT_CFG)
    names = [i.rule_name for i in issues]
    assert "knee_valgus" not in names


def test_issues_sorted_by_severity():
    rep = _make_rep(
        hip_angle=[85],          # depth warning
        back_angle=[35],          # forward_lean warning
        knee_angle=[160, 165],    # lockout not triggered (max 165 < 170)
    )
    issues = evaluate(rep, _SQUAT_CFG)
    severities = [i.severity for i in issues]
    rank_order = [{"danger": 3, "warning": 2, "info": 1}[s] for s in severities]
    assert rank_order == sorted(rank_order, reverse=True)


def test_merge_adds_ml_label():
    rule_issues: list[FormIssue] = []
    cfg = {**_SQUAT_CFG, "form_rules": {
        **_SQUAT_CFG["form_rules"],
        "butt_wink": {"detection_method": "ml_only", "severity": "warning",
                       "feedback": "Butt wink detected"},
    }}
    merged = merge_issues(rule_issues, "butt_wink", 0.9, cfg, confidence_threshold=0.7)
    assert any(i.rule_name == "butt_wink" for i in merged)


def test_merge_skips_low_confidence():
    rule_issues: list[FormIssue] = []
    merged = merge_issues(rule_issues, "knee_valgus", 0.5, _SQUAT_CFG, confidence_threshold=0.7)
    assert merged == []


def test_merge_skips_good_label():
    rule_issues: list[FormIssue] = []
    merged = merge_issues(rule_issues, "good", 0.99, _SQUAT_CFG)
    assert merged == []
