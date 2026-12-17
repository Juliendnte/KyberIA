import numpy as np
import pandas as pd
import pytest

from kyberia.evaluation import ball_metrics, event_f1, gesture_f1, trajectory_cosine


def test_event_f1_with_tolerance():
    s = event_f1([10, 52, 100], [12, 50, 51], tolerance=3)
    assert (s.tp, s.fp, s.fn) == (2, 1, 1)
    assert s.f1 == pytest.approx(2 / 3)


def test_gesture_f1_per_class():
    pred = pd.DataFrame({"frame": [10, 20], "label": ["serve", "set"]})
    true = pd.DataFrame({"frame": [11, 40], "label": ["serve", "set"]})
    out = gesture_f1(pred, true, tolerance=2).set_index("label")
    assert out.loc["serve", "f1"] == 1 and out.loc["set", "f1"] == 0
    assert out.loc["macro", "f1"] == pytest.approx(0.5)


def test_ball_metrics():
    true = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3],
            "visible": [1, 1, 0, 1],
            "x": [0, 0, np.nan, 0],
            "y": [0, 0, np.nan, 0],
        }
    )
    pred = pd.DataFrame(
        {
            "frame": [0, 1, 2, 3],
            "visible": [1, 1, 1, 0],
            "x": [1, 50, 5, np.nan],
            "y": [0, 0, 5, np.nan],
        }
    )
    m = ball_metrics(pred, true, max_dist_px=4)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 2)


def test_trajectory_cosine():
    t = np.stack([np.arange(10.0), np.zeros(10)], axis=1)
    assert trajectory_cosine(t + 5, t) == pytest.approx(1.0)
    assert trajectory_cosine(t[::-1], t) == pytest.approx(-1.0)
