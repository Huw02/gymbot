"""
Record exercise reps from webcam, extract angles, save to CSV.

Each run uses a unique session folder under data/processed/<exercise>/session_<timestamp>/
so batches (e.g. 10 good then 10 bad) never overwrite earlier reps.

Usage:
  python -m src.data.collector --exercise squat
  python -m src.data.collector --exercise squat --output data/raw/custom.csv
"""
from __future__ import annotations
import csv
from datetime import datetime
import time
from pathlib import Path

import cv2

from src.analysis.exercise_config import load_exercise, load_settings
from src.analysis.rep_counter import RepCounter
from src.feedback import overlay as ov
from src.pose.angles import compute_angles
from src.pose.extractor import PoseExtractor


def collect(exercise_name: str, output_path: str | None = None, source: int | str = 0):
    cfg = load_exercise(exercise_name)
    settings = load_settings()
    cam_cfg = settings.get("camera", {})

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    processed_dir = Path("data/processed") / exercise_name / f"session_{session_id}"
    processed_dir.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        raw_dir = Path("data/raw") / exercise_name
        raw_dir.mkdir(parents=True, exist_ok=True)
        output = raw_dir / f"session_{session_id}.csv"
    else:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 720))

    rep_counter = RepCounter(cfg, smoothing_window=settings["analysis"]["angle_smoothing_window"])
    angle_defs = cfg.get("angles", {})

    recording = False
    frame_rows: list[dict] = []
    frame_idx = 0
    rep_file_seq = 0

    print(f"Session:      session_{session_id}")
    print(f"Rep CSVs:     {processed_dir}")
    print(f"Raw frames:   {output}")
    print("Press SPACE to start/stop recording. Press Q to quit.")

    with PoseExtractor(**{k: v for k, v in settings["pose"].items()
                          if k in ("model_complexity",
                                   "min_detection_confidence",
                                   "min_tracking_confidence",
                                   "smooth_landmarks")}) as extractor:

        fieldnames_written = False
        csv_file = None
        writer = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            result = extractor.extract(frame)
            if result is None:
                ov.draw_no_pose_warning(frame)
                cv2.imshow("Collector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            side_lm = result["side_landmarks"]
            angles = compute_angles(side_lm, angle_defs)

            if recording:
                rep_counter.update(angles)
                row = {"frame": frame_idx, "timestamp": time.time(), "side": result["side"]}
                row.update({f"angle_{k}": v for k, v in angles.items()})
                for jname, jval in side_lm.items():
                    row[f"lm_{jname}_x"] = jval[0]
                    row[f"lm_{jname}_y"] = jval[1]
                    row[f"lm_{jname}_z"] = jval[2]
                    row[f"lm_{jname}_vis"] = jval[3]
                frame_rows.append(row)

                if not fieldnames_written:
                    fieldnames = list(row.keys())
                    csv_file = open(output, "w", newline="")
                    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                    writer.writeheader()
                    fieldnames_written = True

                if writer:
                    writer.writerow(row)

                if rep_counter.rep_just_completed():
                    rep = rep_counter.get_last_rep()
                    if rep.angle_sequences:
                        rep_file_seq += 1
                        rep_path = processed_dir / f"rep_{rep_file_seq:04d}.csv"
                        _save_rep(rep, rep_path)
                        print(f"Rep {rep_file_seq} saved to {rep_path}")

            ov.draw_skeleton(frame, result["raw"], severity="good")
            ov.draw_angles(frame, side_lm, angles)
            ov.draw_rep_count(frame, rep_counter.rep_count)
            ov.draw_phase(frame, rep_counter.phase)

            status = "RECORDING" if recording else "PAUSED — press SPACE to record"
            color = (0, 0, 255) if recording else (200, 200, 200)
            cv2.putText(frame, status, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Collector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                recording = not recording
                if recording:
                    rep_counter.reset()
                    frame_rows = []
                    print("Recording started.")
                else:
                    print(f"Recording stopped. {rep_counter.rep_count} reps captured.")

            frame_idx += 1

    if csv_file:
        csv_file.close()

    cap.release()
    cv2.destroyAllWindows()
    print(f"Raw data saved to {output}")


def _save_rep(rep, path: Path):
    import csv
    if not rep.angle_sequences:
        return
    angle_names = list(rep.angle_sequences.keys())
    max_len = max(len(v) for v in rep.angle_sequences.values())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame"] + angle_names)
        writer.writeheader()
        for i in range(max_len):
            row = {"frame": i}
            for name in angle_names:
                seq = rep.angle_sequences[name]
                row[name] = seq[i] if i < len(seq) else ""
            writer.writerow(row)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True)
    parser.add_argument(
        "--output",
        default=None,
        help="Optional raw frame CSV path (default: data/raw/<exercise>/session_<timestamp>.csv)",
    )
    parser.add_argument("--source", default=0)
    args = parser.parse_args()
    source = int(args.source) if str(args.source).isdigit() else args.source
    collect(args.exercise, output_path=args.output, source=source)
