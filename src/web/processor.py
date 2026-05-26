"""
FrameProcessor: stateful per-connection analysis pipeline.

Receives raw JPEG bytes from the browser, runs the full pipeline
(pose → angles → rep_counter → rule_engine → overlay), and returns
a serialisable dict ready to send back over the WebSocket.
"""
from __future__ import annotations
import base64

import cv2
import numpy as np

from src.analysis.exercise_config import load_exercise, load_settings
from src.analysis.ml_classifier import MLClassifier
from src.analysis.rep_counter import RepCounter
from src.analysis.rule_engine import evaluate, merge_issues
from src.feedback import overlay as ov
from src.feedback.text_feedback import TextFeedback
from src.pose.angles import compute_angles
from src.pose.extractor import PoseExtractor


class FrameProcessor:
    """One instance per WebSocket connection — not thread-safe, not shared."""

    def __init__(self, exercise_name: str):
        cfg = load_exercise(exercise_name)
        settings = load_settings()

        analysis_cfg = settings.get("analysis", {})
        pose_cfg     = settings.get("pose", {})
        display_cfg  = settings.get("display", {})

        self._cfg         = cfg
        self._display_cfg = display_cfg
        self._angle_defs  = cfg.get("angles", {})
        self._language    = settings.get("feedback", {}).get("language", "en")
        self._use_ml      = analysis_cfg.get("use_ml_model", True)
        self._ml_threshold = analysis_cfg.get("ml_confidence_threshold", 0.75)
        self._decay       = analysis_cfg.get("form_score_decay", 0.95)
        self._form_score  = 100.0
        self._low_conf_frames = 0

        self._extractor    = PoseExtractor(
            model_complexity=pose_cfg.get("model_complexity", 1),
            min_detection_confidence=pose_cfg.get("min_detection_confidence", 0.5),
            min_tracking_confidence=pose_cfg.get("min_tracking_confidence", 0.5),
            smooth_landmarks=pose_cfg.get("smooth_landmarks", True),
        )
        self._rep_counter   = RepCounter(cfg, smoothing_window=analysis_cfg.get("angle_smoothing_window", 5))
        self._ml_classifier = MLClassifier(cfg)
        self._text_feedback = TextFeedback()
        self._show_skeleton = True

    # ------------------------------------------------------------------

    def process(self, jpeg_bytes: bytes) -> dict:
        nparr = np.frombuffer(jpeg_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"type": "error", "message": "Could not decode frame"}

        result = self._extractor.extract(frame)

        if result is None:
            self._low_conf_frames += 1
            ov.draw_no_pose_warning(frame)
            if self._low_conf_frames > 30:
                ov.draw_low_confidence_warning(frame)
            return self._encode(frame)

        self._low_conf_frames = 0
        side_lm = result["side_landmarks"]
        raw_lm  = result["raw"]
        angles  = compute_angles(side_lm, self._angle_defs)

        self._rep_counter.update(angles)

        if self._rep_counter.rep_just_completed():
            rep         = self._rep_counter.get_last_rep()
            rule_issues = evaluate(rep, self._cfg, language=self._language)

            if self._use_ml and self._ml_classifier.is_loaded():
                ml_label, ml_conf = self._ml_classifier.predict(rep)
                all_issues = merge_issues(
                    rule_issues, ml_label, ml_conf, self._cfg,
                    language=self._language,
                    confidence_threshold=self._ml_threshold,
                )
            else:
                all_issues = rule_issues

            self._text_feedback.update(all_issues)

            if all_issues:
                penalty = {"danger": 15, "warning": 8, "info": 2}
                self._form_score -= penalty.get(all_issues[0].severity, 0)
                self._form_score  = max(0.0, self._form_score)
            else:
                self._form_score = min(100.0, self._form_score + 2)
        else:
            self._form_score = self._form_score * self._decay + (1 - self._decay) * 100

        self._text_feedback.tick()

        if self._show_skeleton:
            ov.draw_skeleton(frame, raw_lm,
                             thickness=self._display_cfg.get("skeleton_thickness", 2),
                             severity=self._text_feedback.current_severity)
        ov.draw_angles(frame, side_lm, angles)
        ov.draw_rep_count(frame, self._rep_counter.rep_count)
        ov.draw_phase(frame, self._rep_counter.phase)
        ov.draw_form_score(frame, self._form_score)

        return self._encode(frame)

    def _encode(self, frame: np.ndarray) -> dict:
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
        feedback = None
        if self._text_feedback.current_message:
            feedback = {
                "message":  self._text_feedback.current_message,
                "severity": self._text_feedback.current_severity,
                "rule":     self._text_feedback.current_rule,
            }
        return {
            "type":     "frame",
            "image":    base64.b64encode(jpeg.tobytes()).decode(),
            "phase":    self._rep_counter.phase.value,
            "reps":     self._rep_counter.rep_count,
            "score":    round(self._form_score, 1),
            "feedback": feedback,
        }

    def toggle_skeleton(self):
        self._show_skeleton = not self._show_skeleton

    def close(self):
        self._extractor.close()
