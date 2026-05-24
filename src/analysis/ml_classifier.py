from __future__ import annotations
from pathlib import Path

import numpy as np


def _resample(sequence: list[float], target_len: int) -> np.ndarray:
    if len(sequence) == 0:
        return np.zeros(target_len)
    x_old = np.linspace(0, 1, len(sequence))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, sequence)


def _build_feature_vector(rep_sequences: dict[str, list[float]],
                           feature_names: list[str],
                           seq_len: int) -> np.ndarray:
    """Must match _extract_features() in src/data/trainer.py exactly."""
    features: list[float] = []
    for name in feature_names:
        seq = rep_sequences.get(name, [0.0])
        resampled = _resample(seq, seq_len)
        features.extend(resampled.tolist())
        features.append(float(np.min(resampled)))
        features.append(float(np.max(resampled)))
        features.append(float(np.max(resampled) - np.min(resampled)))
        features.append(float(np.mean(resampled)))
        features.append(float(np.std(resampled)))
    return np.array(features)


class MLClassifier:
    def __init__(self, exercise_config: dict, models_dir: str = "models"):
        ml_cfg = exercise_config.get("ml_model", {})
        self._feature_names: list[str] = ml_cfg.get("features", [])
        self._seq_len: int = ml_cfg.get("sequence_length", 15)
        self._labels: list[str] = ml_cfg.get("labels", [])
        self._model = None
        self._label_encoder = None
        self._model_type: str = "none"

        model_path = Path(models_dir) / Path(ml_cfg.get("path", "")).name
        if not model_path.exists():
            model_path = Path(ml_cfg.get("path", ""))

        if model_path.exists():
            self._load(model_path)

    def _load(self, path: Path):
        suffix = path.suffix.lower()
        if suffix == ".pkl":
            import joblib
            data = joblib.load(path)
            if isinstance(data, dict):
                self._model = data["model"]
                self._label_encoder = data.get("label_encoder")
            else:
                self._model = data
            self._model_type = "sklearn"
        elif suffix == ".onnx":
            import onnxruntime as ort
            self._model = ort.InferenceSession(str(path))
            self._model_type = "onnx"

    def is_loaded(self) -> bool:
        return self._model is not None

    def predict(self, rep) -> tuple[str | None, float]:
        if not self.is_loaded():
            return None, 0.0

        flat = _build_feature_vector(
            rep.angle_sequences, self._feature_names, self._seq_len
        ).reshape(1, -1)

        if self._model_type == "sklearn":
            pred = self._model.predict(flat)[0]
            proba = self._model.predict_proba(flat)[0]
            conf = float(np.max(proba))
            if self._label_encoder is not None:
                label = str(self._label_encoder.inverse_transform([pred])[0])
            else:
                label = str(pred)
            return label, conf

        elif self._model_type == "onnx":
            input_name = self._model.get_inputs()[0].name
            outputs = self._model.run(None, {input_name: flat.astype(np.float32)})
            label_idx = int(np.argmax(outputs[0]))
            conf = float(np.max(outputs[0]))
            label = self._labels[label_idx] if label_idx < len(self._labels) else "unknown"
            return label, conf

        return None, 0.0
