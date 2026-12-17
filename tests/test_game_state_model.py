"""Classifieur JEU / NON_JEU : caractéristiques du ballon et post-traitement."""

import numpy as np
import pandas as pd
import pytest

from kyberia.analysis.game_state import GameStateModel
from kyberia.analysis.match import MatchData, VideoInfo
from kyberia.analysis.rally_features import ball_features


def ball_table(visible):
    n = len(visible)
    vis = np.asarray(visible, dtype=bool)
    return pd.DataFrame(
        {
            "frame": np.arange(n),
            "time_s": np.arange(n) / 10,
            "visible": vis.astype(int),
            "x": np.where(vis, np.arange(n) * 10.0, np.nan),
            "y": np.where(vis, 100.0, np.nan),
            "score": np.where(vis, 0.9, 0.0),
        }
    )


def test_features_no_nan_and_gaps():
    ball = ball_table([0, 0, 1, 1, 0, 0, 0, 1])
    f = ball_features(ball, fps=10, width=1000, height=500, windows_s=(0.5,))
    assert len(f) == 8 and not f.isna().any().any()
    # 0,8 s = jamais vu avant (longueur du match)
    assert f["gap_prev_s"].tolist()[:5] == pytest.approx([0.8, 0.8, 0.0, 0.0, 0.1])
    assert f["gap_next_s"].tolist()[4:] == pytest.approx([0.3, 0.2, 0.1, 0.0])
    assert f.loc[3, "speed_mean_0.5s"] > 0  # 10 px / frame -> 0,1 largeur par seconde


def test_apply_fills_short_gaps_and_drops_short_rallies():
    fps, n = 10, 200
    match = MatchData(VideoInfo("v.mp4", fps, 1920, 1080, n), ball_table([1] * n), None, None)
    proba = np.zeros(n)
    proba[20:60] = 0.9
    proba[40:45] = 0.1  # coupure de 0,5 s : même échange
    proba[100:110] = 0.9  # 1 s < min_rally_s : pas un échange
    proba[150:180] = 0.9
    GameStateModel(model="", threshold=0.5, max_gap_s=3, min_rally_s=1.5).apply(match, proba)
    r = match.table("rallies")
    assert r[["start_frame", "end_frame"]].values.tolist() == [[20, 59], [150, 179]]
    assert match.ball.loc[105, "state_reason"] == "echange_trop_court"
    assert match.ball.loc[42, "game_state"] == "JEU"
