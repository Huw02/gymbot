"""
CLI labeling tool for collected reps.

Usage:
  python -m src.data.labeler --exercise squat --session data/processed/squat/session_20260511_143022_123456/
  python -m src.data.labeler --exercise squat --session data/processed/squat/ --recursive
"""
from __future__ import annotations
import csv
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.analysis.exercise_config import load_exercise


def label_session(
    exercise_name: str,
    session_dir: str,
    annotator: str = "anonymous",
    *,
    recursive: bool = False,
):
    cfg = load_exercise(exercise_name)
    labels_cfg = cfg.get("ml_model", {}).get("labels", [])
    session_path = Path(session_dir)
    if recursive:
        rep_files = sorted(session_path.rglob("rep_*.csv"))
    else:
        rep_files = sorted(session_path.glob("rep_*.csv"))

    if not rep_files:
        hint = " Try --recursive if reps are under session_* subfolders." if not recursive else ""
        print(f"No rep files found in {session_dir}.{hint}")
        return

    output_path = Path("data/labeled") / f"{exercise_name}_labels.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    existing_reps: set[str] = set()
    if output_path.exists():
        with open(output_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                existing_reps.add(row["rep_file"])

    mode = "recursive" if recursive else "single folder"
    print(f"Found {len(rep_files)} reps ({mode}). Labels: {labels_cfg}")
    print("Press Ctrl+C to quit. Labeled reps are saved immediately.\n")

    with open(output_path, "a", newline="") as f:
        fieldnames = ["rep_file", "label", "annotator", "timestamp", "session"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if output_path.stat().st_size == 0:
            writer.writeheader()

        current_session: str = ""
        labeled_count = 0
        total = len([r for r in rep_files if str(r) not in existing_reps])

        for rep_file in rep_files:
            rel_path = str(rep_file)
            if rel_path in existing_reps:
                print(f"Skipping already-labeled: {rep_file.name}")
                continue

            session_folder = rep_file.parent.name
            if session_folder != current_session:
                current_session = session_folder
                print(f"\n{'─' * 60}")
                print(f"  SESSION: {session_folder}")
                print(f"{'─' * 60}")

            labeled_count += 1
            sequences = _load_rep_csv(rep_file)
            if not sequences:
                continue

            _plot_rep(sequences, rep_file.name, exercise_name)

            label = _prompt_label(labels_cfg, rep_file.name, labeled_count, total, session_folder)
            if label is None:
                break
            if label == "__delete__":
                rep_file.unlink()
                print(f"Deleted: {rep_file.name}\n")
                continue

            writer.writerow({
                "rep_file": rel_path,
                "label": label,
                "annotator": annotator,
                "timestamp": time.time(),
                "session": session_dir,
            })
            f.flush()
            print(f"Saved: {rep_file.name} -> {label}\n")

    print(f"\nLabels saved to {output_path}")


def _load_rep_csv(path: Path) -> dict[str, list[float]]:
    sequences: dict[str, list[float]] = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k == "frame":
                    continue
                if v == "":
                    continue
                sequences.setdefault(k, []).append(float(v))
    return sequences


def _plot_rep(sequences: dict, title: str, exercise: str):
    plt.figure(figsize=(10, 4))
    for name, values in sequences.items():
        plt.plot(values, label=name)
    plt.title(f"{exercise} — {title}")
    plt.xlabel("Frame")
    plt.ylabel("Angle (degrees)")
    plt.legend()
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.5)


def _prompt_label(
    labels: list[str],
    rep_name: str,
    current: int = 0,
    total: int = 0,
    session: str = "",
) -> str | None:
    progress = f"[{current}/{total}]" if total else ""
    session_hint = f"  session: {session}" if session else ""
    print(f"\nRep: {rep_name}  {progress}{session_hint}")
    for i, label in enumerate(labels):
        print(f"  {i}: {label}")
    print("  s: skip   d: delete file   q: quit")

    while True:
        choice = input("Label: ").strip().lower()
        if choice == "q":
            plt.close("all")
            return None
        if choice == "s":
            plt.close("all")
            return None
        if choice == "d":
            plt.close("all")
            return "__delete__"
        if choice.isdigit():
            idx = int(choice)
            if 0 <= idx < len(labels):
                plt.close("all")
                return labels[idx]
        if choice in labels:
            plt.close("all")
            return choice
        print(f"Invalid. Enter 0-{len(labels)-1}, label name, 's', 'd', or 'q'.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--annotator", default="anonymous")
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Include rep_*.csv in all session_* subfolders under --session",
    )
    args = parser.parse_args()
    label_session(args.exercise, args.session, args.annotator, recursive=args.recursive)
