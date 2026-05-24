from __future__ import annotations
import cv2
import numpy as np

from src.analysis.rep_counter import Phase

_COLOR_GOOD = (0, 200, 0)
_COLOR_WARN = (0, 200, 255)
_COLOR_DANGER = (0, 50, 255)
_COLOR_INFO = (200, 200, 200)
_COLOR_WHITE = (255, 255, 255)
_COLOR_BLACK = (0, 0, 0)

_SEVERITY_COLOR = {
    "good": _COLOR_GOOD,
    "info": _COLOR_INFO,
    "warning": _COLOR_WARN,
    "danger": _COLOR_DANGER,
}


def _put_text(frame, text, pos, color=_COLOR_WHITE, scale=0.7, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, _COLOR_BLACK, thickness + 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_skeleton(frame: np.ndarray, raw_landmarks: dict, thickness: int = 2,
                  severity: str = "good"):
    color = _SEVERITY_COLOR.get(severity, _COLOR_GOOD)
    h, w = frame.shape[:2]

    connections = [
        ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ]

    for a_name, b_name in connections:
        a = raw_landmarks.get(a_name)
        b = raw_landmarks.get(b_name)
        if a is None or b is None:
            continue
        if a[3] < 0.4 or b[3] < 0.4:
            continue
        pt_a = (int(a[0]), int(a[1]))
        pt_b = (int(b[0]), int(b[1]))
        cv2.line(frame, pt_a, pt_b, color, thickness)

    for name, lm in raw_landmarks.items():
        if lm[3] < 0.4:
            continue
        cv2.circle(frame, (int(lm[0]), int(lm[1])), 5, color, -1)


def draw_angles(frame: np.ndarray, side_landmarks: dict, angles: dict[str, float]):
    JOINT_FOR_ANGLE = {
        "knee_angle": "knee",
        "hip_angle": "hip",
        "elbow_angle": "elbow",
        "back_angle": "shoulder",
        "ankle_angle": "ankle",
        "shoulder_angle": "shoulder",
    }

    for angle_name, value in angles.items():
        joint = JOINT_FOR_ANGLE.get(angle_name)
        if joint is None:
            continue
        lm = side_landmarks.get(joint)
        if lm is None:
            continue
        pos = (int(lm[0]) + 10, int(lm[1]) - 10)
        _put_text(frame, f"{angle_name.split('_')[0]}: {value:.0f}°", pos,
                  color=_COLOR_WHITE, scale=0.5, thickness=1)


def draw_phase(frame: np.ndarray, phase: Phase):
    h, w = frame.shape[:2]
    text = phase.value
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    x = (w - tw) // 2
    _put_text(frame, text, (x, 40), color=_COLOR_WHITE, scale=0.8, thickness=2)


def draw_rep_count(frame: np.ndarray, rep_count: int):
    _put_text(frame, f"Reps: {rep_count}", (15, 40), color=_COLOR_WHITE, scale=0.9, thickness=2)


def draw_form_score(frame: np.ndarray, score: float):
    h, w = frame.shape[:2]
    text = f"Form: {score:.0f}"
    color = _COLOR_GOOD if score >= 80 else (_COLOR_WARN if score >= 60 else _COLOR_DANGER)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    _put_text(frame, text, (w - tw - 15, 40), color=color, scale=0.9, thickness=2)


def draw_feedback_panel(frame: np.ndarray, message: str, severity: str = "info"):
    if not message:
        return
    h, w = frame.shape[:2]
    panel_h = 60
    panel = frame[h - panel_h:h, :].copy()
    color = _SEVERITY_COLOR.get(severity, _COLOR_INFO)
    overlay = np.zeros_like(panel)
    overlay[:] = (30, 30, 30)
    cv2.addWeighted(overlay, 0.7, panel, 0.3, 0, panel)
    frame[h - panel_h:h, :] = panel
    cv2.rectangle(frame, (0, h - panel_h), (w, h), color, 3)

    lines = _wrap_text(message, w - 20, scale=0.65)
    for i, line in enumerate(lines[:2]):
        y = h - panel_h + 20 + i * 22
        _put_text(frame, line, (10, y), color=color, scale=0.65, thickness=1)


def draw_no_pose_warning(frame: np.ndarray):
    h, w = frame.shape[:2]
    _put_text(frame, "No pose detected", (w // 2 - 100, h // 2),
              color=_COLOR_DANGER, scale=1.0, thickness=2)


def draw_low_confidence_warning(frame: np.ndarray):
    h, w = frame.shape[:2]
    _put_text(frame, "Low detection confidence — check lighting",
              (10, h - 80), color=_COLOR_WARN, scale=0.6, thickness=1)


def _wrap_text(text: str, max_width_px: int, scale: float) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for word in words:
        test = (current + " " + word).strip()
        (tw, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        if tw > max_width_px and current:
            lines.append(current)
            current = word
        else:
            current = test
    if current:
        lines.append(current)
    return lines
