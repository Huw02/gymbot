from __future__ import annotations
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions

_MODEL_URLS = {
    0: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    1: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    2: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}
_MODEL_FILENAMES = {
    0: "pose_landmarker_lite.task",
    1: "pose_landmarker_full.task",
    2: "pose_landmarker_heavy.task",
}

_LANDMARK_NAMES = {
    0: "nose",
    11: "left_shoulder",  12: "right_shoulder",
    13: "left_elbow",     14: "right_elbow",
    15: "left_wrist",     16: "right_wrist",
    23: "left_hip",       24: "right_hip",
    25: "left_knee",      26: "right_knee",
    27: "left_ankle",     28: "right_ankle",
    29: "left_heel",      30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index",
}


def _ensure_model(complexity: int, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    filename = _MODEL_FILENAMES[complexity]
    path = models_dir / filename
    if not path.exists():
        url = _MODEL_URLS[complexity]
        print(f"Downloading MediaPipe model: {filename} ...")
        urllib.request.urlretrieve(url, path)
        print(f"Saved to {path}")
    return path


class PoseExtractor:
    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        smooth_landmarks: bool = True,
        models_dir: str = "models",
    ):
        model_path = _ensure_model(model_complexity, Path(models_dir))

        options = PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._preferred_side: str | None = None
        self._start_time = time.time()

    def extract(self, bgr_frame: np.ndarray) -> dict | None:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - self._start_time) * 1000)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_landmarks:
            return None

        h, w = bgr_frame.shape[:2]
        lm_list = result.pose_landmarks[0]  # first (only) detected person

        landmarks: dict[str, tuple[float, float, float, float]] = {}
        for idx, name in _LANDMARK_NAMES.items():
            lm = lm_list[idx]
            landmarks[name] = (lm.x * w, lm.y * h, lm.z, lm.visibility)

        side = self._pick_side(landmarks)
        self._preferred_side = side

        return {
            "raw": landmarks,
            "side": side,
            "side_landmarks": self._side_landmarks(landmarks, side),
        }

    def _pick_side(self, lm: dict) -> str:
        def avg_vis(*names):
            vals = [lm[n][3] for n in names if n in lm]
            return sum(vals) / len(vals) if vals else 0.0

        left_vis = avg_vis("left_shoulder", "left_hip", "left_knee", "left_ankle")
        right_vis = avg_vis("right_shoulder", "right_hip", "right_knee", "right_ankle")

        if self._preferred_side and abs(left_vis - right_vis) < 0.15:
            return self._preferred_side
        return "left" if left_vis >= right_vis else "right"

    def _side_landmarks(self, lm: dict, side: str) -> dict[str, tuple]:
        prefix = side + "_"
        out = {}
        for name, val in lm.items():
            if name.startswith(prefix):
                out[name[len(prefix):]] = val
            elif not name.startswith("left_") and not name.startswith("right_"):
                out[name] = val
        return out

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
