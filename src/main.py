"""
Exercise Form Checker — main entry point.

Usage:
  python -m src.main --exercise squat
  python -m src.main --exercise deadlift --source video.mp4
  python -m src.main --exercise squat --mode collect
"""
from __future__ import annotations
import sys
import click
import cv2
import numpy as np

from src.analysis.exercise_config import load_exercise, load_settings, available_exercises
from src.analysis.ml_classifier import MLClassifier
from src.analysis.rep_counter import RepCounter
from src.analysis.rule_engine import evaluate, merge_issues
from src.feedback import overlay as ov
from src.feedback.llm_feedback import LLMFeedback
from src.feedback.text_feedback import TextFeedback
from src.feedback.voice_feedback import VoiceFeedback
from src.pose.angles import compute_angles
from src.pose.extractor import PoseExtractor


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command()
@click.option("--exercise", "-e", required=True,
              type=click.Choice(available_exercises(), case_sensitive=False),
              help="Exercise to analyze")
@click.option("--source", "-s", default="0",
              help="Video source: 0 (webcam), integer camera index, or path to video file")
@click.option("--mode", "-m", default="analyze",
              type=click.Choice(["analyze", "collect"]),
              help="analyze = live feedback, collect = record data")
@click.option("--config", default=None, help="Path to settings.yaml override")
def run(exercise: str, source: str, mode: str, config: str | None):
    """Run the exercise form checker."""
    if mode == "collect":
        from src.data.collector import collect
        src = int(source) if source.isdigit() else source
        collect(exercise, output_path=None, source=src)
        return

    settings = load_settings(config)
    cfg = load_exercise(exercise)
    src = int(source) if source.isdigit() else source

    _run_analysis(exercise, cfg, settings, src)


def _run_analysis(exercise_name: str, cfg: dict, settings: dict, source):
    cam_cfg = settings.get("camera", {})
    display_cfg = settings.get("display", {})
    analysis_cfg = settings.get("analysis", {})
    pose_cfg = settings.get("pose", {})

    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 720))

    if not cap.isOpened():
        print(f"Error: cannot open video source {source}", file=sys.stderr)
        sys.exit(1)

    text_feedback = TextFeedback()
    voice_feedback = VoiceFeedback(settings)
    rep_counter = RepCounter(cfg, smoothing_window=analysis_cfg.get("angle_smoothing_window", 5))
    ml_classifier = MLClassifier(cfg)
    llm = LLMFeedback() if analysis_cfg.get("use_llm", False) else None

    angle_defs = cfg.get("angles", {})
    use_ml = analysis_cfg.get("use_ml_model", True)
    ml_threshold = analysis_cfg.get("ml_confidence_threshold", 0.7)
    language = settings.get("feedback", {}).get("language", "en")
    form_score = 100.0
    decay = analysis_cfg.get("form_score_decay", 0.95)

    low_conf_frames = 0
    window_name = display_cfg.get("window_name", "Exercise Form Checker")

    with PoseExtractor(
        model_complexity=pose_cfg.get("model_complexity", 2),
        min_detection_confidence=pose_cfg.get("min_detection_confidence", 0.5),
        min_tracking_confidence=pose_cfg.get("min_tracking_confidence", 0.5),
        smooth_landmarks=pose_cfg.get("smooth_landmarks", True),
    ) as extractor:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = extractor.extract(frame)

            if result is None:
                low_conf_frames += 1
                ov.draw_no_pose_warning(frame)
                if low_conf_frames > 30:
                    ov.draw_low_confidence_warning(frame)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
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

                if llm and llm.is_available():
                    cue = llm.generate_cue(exercise_name, all_issues)
                    if cue and all_issues:
                        all_issues[0].feedback = cue

                text_feedback.update(all_issues)
                voice_feedback.queue(all_issues)

                if all_issues:
                    penalty = {"danger": 15, "warning": 8, "info": 2}
                    form_score -= penalty.get(all_issues[0].severity, 0)
                    form_score = max(0.0, form_score)
                else:
                    form_score = min(100.0, form_score + 2)
            else:
                form_score = form_score * decay + (1 - decay) * 100

            text_feedback.tick()

            if display_cfg.get("show_skeleton", True):
                ov.draw_skeleton(frame, raw_lm,
                                 thickness=display_cfg.get("skeleton_thickness", 2),
                                 severity=text_feedback.current_severity)

            if display_cfg.get("show_angles", True):
                ov.draw_angles(frame, side_lm, angles)

            if display_cfg.get("show_rep_count", True):
                ov.draw_rep_count(frame, rep_counter.rep_count)

            if display_cfg.get("show_phase", True):
                ov.draw_phase(frame, rep_counter.phase)

            if display_cfg.get("show_form_score", True):
                ov.draw_form_score(frame, form_score)

            if text_feedback.current_message:
                ov.draw_feedback_panel(
                    frame,
                    text_feedback.current_message,
                    text_feedback.current_severity,
                )

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    voice_feedback.stop()
    print(f"\nSession complete. Total reps: {rep_counter.rep_count}")


@cli.command()
@click.option("--host", default="127.0.0.1", help="Bind address")
@click.option("--port", default=8000, help="Port")
@click.option("--reload", is_flag=True, default=False, help="Auto-reload on code changes")
def web(host: str, port: int, reload: bool):
    """Start the web UI (browser-based analysis + voice studio)."""
    import uvicorn
    uvicorn.run("src.web.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    cli()
