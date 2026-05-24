from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

from src.pose.angles import smooth


class Phase(str, Enum):
    STANDING = "STANDING"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM"
    ASCENDING = "ASCENDING"


@dataclass
class RepData:
    rep_number: int
    frame_start: int
    frame_end: int
    angle_sequences: dict[str, list[float]] = field(default_factory=dict)

    @property
    def duration_frames(self) -> int:
        return self.frame_end - self.frame_start

    def min_angle(self, name: str) -> float:
        seq = self.angle_sequences.get(name, [])
        return float(np.min(seq)) if seq else 0.0

    def max_angle(self, name: str) -> float:
        seq = self.angle_sequences.get(name, [])
        return float(np.max(seq)) if seq else 0.0


class RepCounter:
    def __init__(self, exercise_config: dict, smoothing_window: int = 5):
        rd = exercise_config["rep_detection"]
        self._tracking_angle: str = rd["tracking_angle"]
        self._inverted: bool = rd.get("tracking_inverted", False)
        self._standing_low, self._standing_high = rd["standing_range"]
        self._bottom_low, self._bottom_high = rd["bottom_range"]
        self._min_frames: int = rd["min_rep_duration_frames"]
        self._max_frames: int = rd["max_rep_duration_frames"]
        self._smoothing = smoothing_window

        self._phase = Phase.STANDING
        self._frame_index = 0
        self._rep_count = 0

        self._current_rep_start = 0
        self._angle_buffer: dict[str, list[float]] = {}

        self._completed_rep: RepData | None = None  # set only for the frame it completes
        self._last_rep: RepData | None = None       # persists until the next rep completes

        self._recent_tracking: deque[float] = deque(maxlen=smoothing_window)

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def rep_count(self) -> int:
        return self._rep_count

    def update(self, angles: dict[str, float]):
        tracking_val = angles.get(self._tracking_angle, 0.0)
        if self._inverted:
            tracking_val = 180.0 - tracking_val
        self._recent_tracking.append(tracking_val)
        smoothed = float(np.mean(self._recent_tracking))

        for name, val in angles.items():
            self._angle_buffer.setdefault(name, []).append(val)

        self._completed_rep = None
        self._advance_state(smoothed)
        self._frame_index += 1

    def _advance_state(self, angle: float):
        if self._phase == Phase.STANDING:
            if angle < self._standing_low:
                self._phase = Phase.DESCENDING
                self._current_rep_start = self._frame_index
                self._angle_buffer = {}

        elif self._phase == Phase.DESCENDING:
            if self._bottom_low <= angle <= self._bottom_high:
                self._phase = Phase.BOTTOM
            elif angle >= self._standing_low:
                # Reversed before reaching bottom — not a real rep
                self._phase = Phase.STANDING

        elif self._phase == Phase.BOTTOM:
            if angle > self._bottom_high:
                self._phase = Phase.ASCENDING

        elif self._phase == Phase.ASCENDING:
            if angle >= self._standing_low:
                duration = self._frame_index - self._current_rep_start
                if self._min_frames <= duration <= self._max_frames:
                    self._rep_count += 1
                    rep = RepData(
                        rep_number=self._rep_count,
                        frame_start=self._current_rep_start,
                        frame_end=self._frame_index,
                        angle_sequences={
                            k: list(v) for k, v in self._angle_buffer.items()
                        },
                    )
                    self._completed_rep = rep
                    self._last_rep = rep
                self._phase = Phase.STANDING
                self._angle_buffer = {}

    def rep_just_completed(self) -> bool:
        return self._completed_rep is not None

    def get_last_rep(self) -> RepData | None:
        return self._last_rep

    def reset(self):
        self._phase = Phase.STANDING
        self._frame_index = 0
        self._rep_count = 0
        self._angle_buffer = {}
        self._completed_rep = None
        self._last_rep = None
        self._recent_tracking.clear()
