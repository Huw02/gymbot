"""
Train a form classifier from labeled rep data.

Usage:
  python -m src.data.trainer --exercise squat --model-type rf
  python -m src.data.trainer --exercise squat --model-type xgb --augment
"""
from __future__ import annotations
import csv
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

from src.analysis.exercise_config import load_exercise


def _resample(sequence: list[float], target_len: int) -> np.ndarray:
    if len(sequence) == 0:
        return np.zeros(target_len)
    x_old = np.linspace(0, 1, len(sequence))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, sequence)


def _load_rep(path: Path) -> dict[str, list[float]]:
    sequences: dict[str, list[float]] = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k == "frame" or v == "":
                    continue
                sequences.setdefault(k, []).append(float(v))
    return sequences


def _extract_features(sequences: dict[str, list[float]],
                       feature_names: list[str], seq_len: int) -> np.ndarray:
    features = []
    for name in feature_names:
        seq = sequences.get(name, [0.0])
        resampled = _resample(seq, seq_len)
        features.extend(resampled)
        features.append(float(np.min(resampled)))
        features.append(float(np.max(resampled)))
        features.append(float(np.max(resampled) - np.min(resampled)))
        features.append(float(np.mean(resampled)))
        features.append(float(np.std(resampled)))
    return np.array(features)


def _augment(X: np.ndarray, y: np.ndarray, noise_std: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    X_aug = X + np.random.normal(0, noise_std, X.shape)
    return np.vstack([X, X_aug]), np.concatenate([y, y])


def _make_model(model_type: str):
    if model_type == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, random_state=42, eval_metric="mlogloss")
    raise ValueError(f"Unknown model type: {model_type}")


def train(exercise_name: str, model_type: str = "rf", augment: bool = False):
    cfg = load_exercise(exercise_name)
    ml_cfg = cfg.get("ml_model", {})
    feature_names: list[str] = ml_cfg.get("features", [])
    seq_len: int = ml_cfg.get("sequence_length", 15)

    labels_path = Path("data/labeled") / f"{exercise_name}_labels.csv"
    if not labels_path.exists():
        print(f"No labels file found at {labels_path}. Run the labeler first.")
        return

    with open(labels_path) as f:
        label_rows = list(csv.DictReader(f))

    X_list, y_list = [], []
    for row in label_rows:
        rep_file = Path(row["rep_file"])
        if not rep_file.exists():
            continue
        sequences = _load_rep(rep_file)
        features = _extract_features(sequences, feature_names, seq_len)
        X_list.append(features)
        y_list.append(row["label"])

    if len(X_list) < 10:
        print(f"Only {len(X_list)} labeled reps found. Need at least 10 to train.")
        return

    X = np.array(X_list)
    le = LabelEncoder()
    y = le.fit_transform(y_list)

    # ── Class distribution ──────────────────────────────────────────────
    counts = Counter(y_list)
    print(f"\n--- {exercise_name} ({model_type}) ---")
    print(f"Total reps: {len(X_list)}")
    print("Class distribution:")
    for label, count in sorted(counts.items()):
        bar = "█" * count
        warn = "  ← low" if count < 10 else ""
        print(f"  {label:<25} {count:>3}  {bar}{warn}")

    # ── Cross-validation (honest evaluation) ────────────────────────────
    # Number of folds limited by the smallest class so stratification works
    min_class_count = min(counts.values())
    n_splits = min(5, min_class_count)

    if n_splits < 2:
        print(f"\nCross-validation skipped: smallest class has only {min_class_count} rep(s).")
        print("Collect more data before trusting these metrics.\n")
        cv_scores = None
    else:
        if n_splits < 5:
            print(f"\nNote: using {n_splits}-fold CV (smallest class has {min_class_count} reps, need 5+ per class for 5-fold)")
        else:
            print(f"\nRunning {n_splits}-fold stratified cross-validation…")

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # cross_val_predict gives each sample a prediction from when it was in the test fold
        y_cv_pred = cross_val_predict(_make_model(model_type), X, y, cv=cv)

        # Per-fold F1 to show variance
        fold_f1s = []
        for train_idx, test_idx in cv.split(X, y):
            m = _make_model(model_type)
            m.fit(X[train_idx], y[train_idx])
            fold_pred = m.predict(X[test_idx])
            fold_f1s.append(f1_score(y[test_idx], fold_pred, average="macro", zero_division=0))

        print(f"\nPer-fold macro F1: {' | '.join(f'{s:.2f}' for s in fold_f1s)}")
        print(f"Mean: {np.mean(fold_f1s):.2f}  Std: {np.std(fold_f1s):.2f}")
        print()
        print(classification_report(y, y_cv_pred, target_names=le.classes_, zero_division=0))
        cv_scores = fold_f1s

    if cv_scores is not None and np.mean(cv_scores) < 0.6:
        print("⚠ Mean F1 below 0.60 — collect more reps before relying on this model.")

    # ── Train final model on all data ────────────────────────────────────
    # CV gave us the honest estimate; final model trains on everything so
    # it has seen as many examples as possible before deployment.
    X_final, y_final = X, y
    if augment:
        X_final, y_final = _augment(X_final, y_final)
        print(f"Augmentation: dataset doubled to {len(X_final)} reps.")

    final_model = _make_model(model_type)
    final_model.fit(X_final, y_final)

    # ── Save ─────────────────────────────────────────────────────────────
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / f"{exercise_name}_classifier.pkl"

    if model_path.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = models_dir / f"{exercise_name}_classifier_{ts}.pkl"
        shutil.copy2(model_path, backup)
        print(f"Previous model backed up to {backup}")

    joblib.dump({"model": final_model, "label_encoder": le}, model_path)
    print(f"Model saved to {model_path}")

    try:
        _export_onnx(final_model, X_final[:1], model_path.with_suffix(".onnx"), le)
    except Exception as e:
        print(f"ONNX export skipped: {e}")


def _export_onnx(model, sample_input: np.ndarray, path: Path, le):
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("float_input", FloatTensorType([None, sample_input.shape[1]]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type)
    with open(path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"ONNX model saved to {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", required=True)
    parser.add_argument("--model-type", default="rf", choices=["rf", "xgb"])
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    train(args.exercise, args.model_type, args.augment)
