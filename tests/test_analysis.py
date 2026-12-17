import json

import numpy as np
import pandas as pd
import pytest

from kyberia.analysis import AnalysisPipeline
from kyberia.analysis.base import runs
from kyberia.analysis.complexes import complexes_for_rally
from kyberia.analysis.court import LANDMARKS, CourtCalibration, CourtCalibrations, zone_of
from kyberia.analysis.match import MatchData, VideoInfo, load_match
from kyberia.analysis.stats import compute_stats
from kyberia.core.config import AnalysisConfig, ComponentConfig, load_config
from kyberia.workflows.match import restats

FPS = 30


def make_match(n_frames: int = 300) -> MatchData:
    """Ballon absent 2 s, puis un échange de 5 s avec un rebond net à t=4 s, puis absent."""
    frame = np.arange(n_frames)
    visible = (frame >= 60) & (frame < 210)
    # 40 px/frame : au-dessus du seuil « ballon immobile » (30 px).
    x = np.where(frame < 120, 100 + 40 * (frame - 60), 2500 - 40 * (frame - 120)).astype(float)
    y = np.full(n_frames, 400.0)
    ball = pd.DataFrame(
        {
            "frame": frame,
            "time_s": frame / FPS,
            "visible": visible.astype(int),
            "x": np.where(visible, x, np.nan),
            "y": np.where(visible, y, np.nan),
            "score": np.where(visible, 0.9, 0.0),
        }
    )
    # Un joueur proche du ballon au moment du rebond (frame 120, x=2500).
    players = pd.DataFrame(
        {
            "frame": [120],
            "track_id": pd.array([7], dtype="Int64"),
            "x1": [2480.0],
            "y1": [350.0],
            "x2": [2540.0],
            "y2": [500.0],
            "score": [0.9],
            "foot_x": [2510.0],
            "foot_y": [500.0],
        }
    )
    gestures = pd.DataFrame(
        {
            "frame": [118],
            "label": ["defense"],
            "score": [0.8],
            "x1": [2482.0],
            "y1": [352.0],
            "x2": [2538.0],
            "y2": [498.0],
        }
    )
    return MatchData(VideoInfo("s.mp4", FPS, 3840, 720, n_frames), ball, players, gestures)


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1])) == [(1, 3), (4, 5)]


def default_config_with_rules() -> AnalysisConfig:
    """default.yaml avec l'étape `game_state` (règles) à la place du classifieur : son fichier
    de modèle n'existe pas en test, et ces tests vérifient l'enchaînement, pas le découpage."""
    cfg = load_config("configs/analysis/default.yaml", AnalysisConfig)
    i = next(i for i, s in enumerate(cfg.steps) if s.name == "game_state_model")
    cfg.steps[i] = ComponentConfig(name="game_state")
    return cfg


def test_default_analysis_end_to_end(tmp_path):
    cfg = default_config_with_rules()
    match = AnalysisPipeline.from_config(cfg).run(make_match())

    rallies = match.tables["rallies"]
    assert len(rallies) == 1 and rallies.iloc[0]["duration_s"] == pytest.approx(5.0)

    contacts = match.tables["contacts"]
    assert len(contacts) == 1 and abs(contacts.iloc[0]["frame"] - 120) <= 1

    action = match.tables["actions"].iloc[0]
    assert action["track_id"] == 7 and action["gesture"] == "defense"

    out = match.save(tmp_path)
    reloaded = MatchData.load(out)
    assert set(reloaded.tables) >= {"rallies", "contacts", "actions", "stats", "summary"}


def test_steps_order_is_checked():
    from kyberia.analysis.stats import Stats

    with pytest.raises(ValueError, match="actions"):
        AnalysisPipeline([Stats()])


def test_short_rally_is_not_play():
    match = make_match()
    match.ball.loc[match.ball["frame"] >= 120, ["visible", "x", "y", "score"]] = [
        0,
        np.nan,
        np.nan,
        0.0,
    ]
    from kyberia.analysis.game_state import GameState

    GameState(min_rally_s=3.0).run(match)
    assert match.tables["rallies"].empty
    assert (match.ball["state_reason"] == "echange_trop_court").sum() == 60


def test_court_projection_and_zones():
    # Image = terrain vu de dessus à 50 px/m, origine (100, 1000), y image vers le haut.
    pts = {
        k: (100 + 50 * x, 1000 - 50 * y)
        for k, (x, y) in LANDMARKS.items()
        if k in ("near_left", "near_right", "far_left", "far_right")
    }
    calib = CourtCalibration.from_landmarks(pts)
    xy = calib.image_to_court(np.array([[100 + 50 * 8, 1000 - 50 * 1]]))
    assert xy[0] == pytest.approx([8, 1], abs=1e-6)

    court_x = np.array([1, 4.5, 8, 1, 8, 1, 8, np.nan])
    court_y = np.array([8, 8, 8, 1, 1, 10, 17, 1])
    side, zone = zone_of(court_x, court_y)
    assert zone.tolist() == [4, 3, 2, 5, 1, 2, 5, 0]
    assert side.tolist()[:7] == ["near"] * 5 + ["far"] * 2 and side[7] == ""

    calibs = CourtCalibrations([CourtCalibration(np.eye(3), 10)])
    assert np.isnan(calibs.project(np.array([5]), np.array([[1.0, 1.0]]))).all()


@pytest.mark.parametrize(
    ("sides", "expected"),
    [
        (["near", "far", "near", "near"], ["K0", "", "K2", "K2"]),
        (["far", "near", "near", "far", "near"], ["", "K1", "K1", "", "K3"]),
        (["near", "", "far", "near", "far", "near"], ["K0", "K0", "", "K2", "", "K3"]),
    ],
)
def test_complexes(sides, expected):
    assert complexes_for_rally(sides) == expected


def test_stats_and_restats(tmp_path):
    match = AnalysisPipeline.from_config(default_config_with_rules()).run(make_match())
    actions = match.tables["actions"]
    actions[["side", "zone", "complex", "outcome"]] = ["near", 5, "K2", "gagne"]
    match.save(tmp_path)

    restats(tmp_path)
    stats = pd.read_csv(tmp_path / "stats.csv")
    assert stats.iloc[0][["complex", "zone", "gesture", "n", "n_gagne"]].tolist() == [
        "K2",
        5,
        "defense",
        1,
        1,
    ]
    assert compute_stats(actions.assign(side="far")).empty


def test_load_match_from_export(tmp_path):
    csv = tmp_path / "predictions.csv"
    pd.DataFrame(
        [
            {
                "source": "v",
                "frame": 1,
                "model": "ball",
                "kind": "point",
                "label": "ball",
                "score": 0.9,
                "x1": 10,
                "y1": 20,
            },
            {
                "source": "v",
                "frame": 1,
                "model": "players",
                "kind": "box",
                "label": "person",
                "score": 0.8,
                "x1": 0,
                "y1": 0,
                "x2": 10,
                "y2": 30,
                "track_id": 3,
            },
        ]
    ).to_csv(csv, index=False)
    (tmp_path / "predictions.meta.json").write_text(
        json.dumps({"source": "v", "fps": 25, "width": 64, "height": 48, "n_frames": 3})
    )
    m = load_match(csv)
    assert m.ball["visible"].tolist() == [0, 1, 0]
    assert m.players.iloc[0][["track_id", "foot_x", "foot_y"]].tolist() == [3, 5, 30]
    assert m.gestures.empty


def test_calibration_normalized_from_seconds():
    """Calibration de l'app web : fractions de l'image + instant en secondes."""
    from kyberia.core.config import CourtCalibrationConfig

    pixels = {"near_left": (100, 1000), "near_right": (1800, 1000), "net_left": (500, 400),
              "net_right": (1400, 400)}  # fmt: skip
    norm = {k: (x / 1920, y / 1080) for k, (x, y) in pixels.items()}
    web = CourtCalibrationConfig(points=norm, normalized=True, from_seconds=2.0)
    start, pts = web.to_pixels(1920, 1080, fps=30)
    assert start == 60
    assert all(np.allclose(pts[k], pixels[k]) for k in pixels)

    by_hand = CourtCalibrations.from_config([CourtCalibrationConfig(points=pixels)])
    from_web = CourtCalibrations.from_config([web], size=(1920, 1080), fps=30)
    assert from_web.items[0].from_frame == 60 and by_hand.items[0].from_frame == 0
    assert np.allclose(from_web.items[0].homography, by_hand.items[0].homography)

    with pytest.raises(ValueError, match="taille et fps"):
        CourtCalibrations.from_config([web])


def test_calibration_config_validation():
    from pydantic import ValidationError

    from kyberia.core.config import CourtCalibrationConfig

    pts = {"near_left": (0.1, 0.9), "near_right": (0.9, 0.9), "net_left": (0.3, 0.4),
           "net_right": (0.7, 0.4)}  # fmt: skip
    with pytest.raises(ValidationError, match="pas les deux"):
        CourtCalibrationConfig(points=pts, from_frame=1, from_seconds=1.0)
    with pytest.raises(ValidationError, match="hors de"):
        CourtCalibrationConfig(points=pts | {"far_left": (1.5, 0.1)}, normalized=True)
