from __future__ import annotations
import base64
import queue
import threading

import cv2

from src.analysis.exercise_config import load_exercise, load_settings
from src.analysis.ml_classifier import MLClassifier
from src.analysis.rep_counter import RepCounter
from src.analysis.rule_engine import evaluate, merge_issues
from src.feedback import overlay as ov
from src.feedback.text_feedback import TextFeedback
from src.pose.angles import compute_angles
from src.pose.extractor import PoseExtractor


class AnalysisSession:
    """
    Runs the full analysis pipeline in a background thread and puts
    serialisable result dicts into `out_queue` for the WebSocket handler.
    """

    def __init__(self, exercise_name: str, out_queue: queue.Queue):
        self._exercise_name = exercise_name
        self._out_queue = out_queue
        self._stop = threading.Event()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, daemon=True)
        t.start()
        return t

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------------
    # Main loop (runs in its own thread)
    # ------------------------------------------------------------------

    def run(self):
        cfg = load_exercise(self._exercise_name)
        settings = load_settings()

        cam_cfg = settings.get("camera", {})
        analysis_cfg = settings.get("analysis", {})
        pose_cfg = settings.get("pose", {})
        display_cfg = settings.get("display", {})
        language = settings.get("feedback", {}).get("language", "en")

        text_feedback = TextFeedback()
        rep_counter = RepCounter(cfg, smoothing_window=analysis_cfg.get("angle_smoothing_window", 5))
        ml_classifier = MLClassifier(cfg)

        angle_defs = cfg.get("angles", {})
        use_ml = analysis_cfg.get("use_ml_model", True)
        ml_threshold = analysis_cfg.get("ml_confidence_threshold", 0.75)
        form_score = 100.0
        decay = analysis_cfg.get("form_score_decay", 0.95)

        cap = cv2.VideoCapture(cam_cfg.get("source", 0))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 720))

        try:
            with PoseExtractor(
                model_complexity=pose_cfg.get("model_complexity", 1),
                min_detection_confidence=pose_cfg.get("min_detection_confidence", 0.5),
                min_tracking_confidence=pose_cfg.get("min_tracking_confidence", 0.5),
                smooth_landmarks=pose_cfg.get("smooth_landmarks", True),
            ) as extractor:

                low_conf_frames = 0

                while not self._stop.is_set():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    result = extractor.extract(frame)

                    if result is None:
                        low_conf_frames += 1
                        ov.draw_no_pose_warning(frame)
                        if low_conf_frames > 30:
                            ov.draw_low_confidence_warning(frame)
                        self._emit(frame, rep_counter, form_score, text_feedback)
                        continue

                    low_conf_frames = 0
                    side_lm = result["side_landmarks"]
                    raw_lm = result["raw"]
                    angles = compute_angles(side_lm, angle_defs)

                    rep_counter.update(angles)

                    if rep_counter.rep_just_completed():
                        rep = rep_counter.get_last_rep()
                        rule_issues = evaluate(rep, cfg, language=language)

                        if use_ml and ml_classifier.is_loaded():
                            ml_label, ml_conf = ml_classifier.predict(rep)
                            all_issues = merge_issues(
                                rule_issues, ml_label, ml_conf, cfg,
                                language=language,
                                confidence_threshold=ml_threshold,
                            )
                        else:
                            all_issues = rule_issues

                        text_feedback.update(all_issues)

                        if all_issues:
                            penalty = {"danger": 15, "warning": 8, "info": 2}
                            form_score -= penalty.get(all_issues[0].severity, 0)
                            form_score = max(0.0, form_score)
                        else:
                            form_score = min(100.0, form_score + 2)
                    else:
                        form_score = form_score * decay + (1 - decay) * 100

                    text_feedback.tick()

                    ov.draw_skeleton(frame, raw_lm,
                                     thickness=display_cfg.get("skeleton_thickness", 2),
                                     severity=text_feedback.current_severity)
                    ov.draw_angles(frame, side_lm, angles)
                    ov.draw_rep_count(frame, rep_counter.rep_count)
                    ov.draw_phase(frame, rep_counter.phase)
                    ov.draw_form_score(frame, form_score)

                    self._emit(frame, rep_counter, form_score, text_feedback)

        finally:
            cap.release()
            # Send terminal message so the WebSocket handler knows to close
            try:
                self._out_queue.put_nowait({"type": "done"})
            except queue.Full:
                pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _emit(self, frame, rep_counter, form_score: float, text_feedback: TextFeedback):
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
        image_b64 = base64.b64encode(jpeg.tobytes()).decode()

        feedback_payload = None
        if text_feedback.current_message:
            feedback_payload = {
                "message": text_feedback.current_message,
                "severity": text_feedback.current_severity,
                "rule": text_feedback.current_rule,
            }

        msg = {
            "type": "frame",
            "image": image_b64,
            "phase": rep_counter.phase.value,
            "reps": rep_counter.rep_count,
            "score": round(form_score, 1),
            "feedback": feedback_payload,
        }

        try:
            self._out_queue.put_nowait(msg)
        except queue.Full:
            pass  # Drop frame — browser is not keeping up
