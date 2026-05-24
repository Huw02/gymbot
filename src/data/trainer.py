"""
Train a form classifier from labeled rep data.

Usage:
  python -m src.data.trainer --exercise squat --model-type rf
  python -m src.data.trainer --exercise squat --model-type xgb --augment
"""
from __future__ import annotations
import csv
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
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
        # Static summary features
        features.append(float(np.min(resampled)))
        features.append(float(np.max(resampled)))
        features.append(float(np.max(resampled) - np.min(resampled)))
        features.append(float(np.mean(resampled)))
        features.append(float(np.std(resampled)))
    return np.array(features)


def _augment(X: np.ndarray, y: np.ndarray, noise_std: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    X_aug = X + np.random.normal(0, noise_std, X.shape)
    return np.vstack([X, X_aug]), np.concatenate([y, y])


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

    if augment:
        X, y = _augment(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_type == "rf":
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == "xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=100, random_state=42, eval_metric="mlogloss")
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n--- {exercise_name} ({model_type}) ---")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / f"{exercise_name}_classifier.pkl"

    # Back up existing model with timestamp before overwriting
    if model_path.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = models_dir / f"{exercise_name}_classifier_{ts}.pkl"
        shutil.copy2(model_path, backup)
        print(f"Previous model backed up to {backup}")

    joblib.dump({"model": model, "label_encoder": le}, model_path)
    print(f"Model saved to {model_path}")

    try:
        _export_onnx(model, X_train[:1], model_path.with_suffix(".onnx"), le)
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
