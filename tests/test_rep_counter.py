import pytest
from src.analysis.rep_counter import RepCounter, Phase

_SQUAT_CFG = {
    "rep_detection": {
        "tracking_angle": "knee_angle",
        "standing_range": [160, 180],
        "bottom_range": [60, 110],
        "min_rep_duration_frames": 4,
        "max_rep_duration_frames": 60,
    }
}


def _feed_squat(counter: RepCounter, n_reps: int, frames_per_rep: int = 20):
    """Simulate n_reps squats: standing -> descend -> bottom -> ascend -> standing."""
    import numpy as np

    def feed_sequence(angles: list[float]):
        for a in angles:
            counter.update({"knee_angle": a})

    for _ in range(n_reps):
        descend = list(np.linspace(170, 80, frames_per_rep // 2))
        ascend = list(np.linspace(80, 170, frames_per_rep // 2))
        feed_sequence(descend + ascend)


def test_counts_one_rep():
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    _feed_squat(counter, 1)
    assert counter.rep_count == 1


def test_counts_five_reps():
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    _feed_squat(counter, 5)
    assert counter.rep_count == 5


def test_phase_transitions():
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    assert counter.phase == Phase.STANDING

    counter.update({"knee_angle": 170})
    assert counter.phase == Phase.STANDING

    counter.update({"knee_angle": 150})
    assert counter.phase == Phase.DESCENDING


def test_rep_data_captured():
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    _feed_squat(counter, 1)
    rep = counter.get_last_rep()
    assert rep is not None
    assert rep.rep_number == 1
    assert "knee_angle" in rep.angle_sequences
    assert len(rep.angle_sequences["knee_angle"]) > 0


def test_rep_data_angles_reasonable():
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    _feed_squat(counter, 1)
    rep = counter.get_last_rep()
    assert rep.min_angle("knee_angle") < 110
    assert rep.max_angle("knee_angle") >= 160


def test_reset_clears_count():
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    _feed_squat(counter, 3)
    assert counter.rep_count == 3
    counter.reset()
    assert counter.rep_count == 0
    assert counter.phase == Phase.STANDING


def test_too_short_rep_not_counted():
    """A very fast movement that completes in fewer than min frames is not counted."""
    counter = RepCounter(_SQUAT_CFG, smoothing_window=1)
    # Feed descent + ascent in only 2 frames (min is 4)
    counter.update({"knee_angle": 80})
    counter.update({"knee_angle": 170})
    assert counter.rep_count == 0
