"""Données d'un match en cours d'analyse : un ensemble de tableaux pandas.

Les étapes d'analyse lisent et enrichissent un `MatchData`. Tout ce qu'elles produisent
est un tableau nommé dans `tables`, sauvegardé en CSV : c'est le format que l'utilisateur
peut ouvrir et corriger à la main (ex. `actions.csv`) avant de recalculer les stats.

Tableaux d'entrée (construits depuis le CSV de prédictions par `load_match`) :

| Tableau    | Une ligne par          | Colonnes                                               |
|------------|------------------------|--------------------------------------------------------|
| `ball`     | frame (dense)          | frame, time_s, visible, x, y, score                    |
| `players`  | détection de joueur    | frame, track_id, x1, y1, x2, y2, score, foot_x, foot_y |
| `gestures` | détection de geste     | frame, label, score, x1, y1, x2, y2                    |

Tableaux produits (voir chaque étape) : `rallies`, `contacts`, `actions`, `stats`.
Coordonnées image en pixels de la vidéo d'origine ; coordonnées terrain en mètres
(voir `court.py`).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from kyberia.analysis.court import CourtCalibrations
from kyberia.core.config import AnalysisInputs
from kyberia.preprocessing.io import meta_path

BALL_COLUMNS = ["frame", "time_s", "visible", "x", "y", "score"]
PLAYER_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2", "score", "foot_x", "foot_y"]
GESTURE_COLUMNS = ["frame", "label", "score", "x1", "y1", "x2", "y2"]


@dataclass
class VideoInfo:
    source: str
    fps: float
    width: int
    height: int
    n_frames: int

    @classmethod
    def read(cls, predictions_csv: str | Path, fps: float | None = None) -> "VideoInfo":
        meta = json.loads(meta_path(predictions_csv).read_text(encoding="utf-8"))
        meta["fps"] = fps or meta.get("fps") or 30.0
        return cls(**meta)


@dataclass
class MatchData:
    video: VideoInfo
    ball: pd.DataFrame
    players: pd.DataFrame
    gestures: pd.DataFrame
    court: CourtCalibrations = field(default_factory=CourtCalibrations)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    # ------------------------------------------------------------ sauvegarde

    def save(self, output_dir: str | Path) -> Path:
        """Écrit chaque tableau en `<nom>.csv` et les infos vidéo en `video.json`."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "video.json").write_text(json.dumps(self.video.__dict__, indent=2))
        for name, df in self.all_tables().items():
            df.to_csv(out / f"{name}.csv", index=False)
        return out

    @classmethod
    def load(cls, output_dir: str | Path) -> "MatchData":
        """Recharge un dossier produit par `save` (ex. après correction de actions.csv)."""
        d = Path(output_dir)
        video = VideoInfo(**json.loads((d / "video.json").read_text()))
        tables = {p.stem: pd.read_csv(p) for p in sorted(d.glob("*.csv"))}
        return cls(
            video=video,
            ball=tables.pop("ball", pd.DataFrame(columns=BALL_COLUMNS)),
            players=tables.pop("players", pd.DataFrame(columns=PLAYER_COLUMNS)),
            gestures=tables.pop("gestures", pd.DataFrame(columns=GESTURE_COLUMNS)),
            tables=tables,
        )

    def all_tables(self) -> dict[str, pd.DataFrame]:
        return {"ball": self.ball, "players": self.players, "gestures": self.gestures} | self.tables

    def table(self, name: str) -> pd.DataFrame:
        if name not in self.tables:
            raise KeyError(
                f"Tableau '{name}' absent : l'étape qui le produit doit tourner avant. "
                f"Présents : {', '.join(self.tables) or '(aucun)'}"
            )
        return self.tables[name]


# ---------------------------------------------------------------- chargement


def load_match(
    predictions_csv: str | Path,
    inputs: AnalysisInputs | None = None,
    court: CourtCalibrations | None = None,
    fps: float | None = None,
) -> MatchData:
    """CSV de `export_predictions_csv` -> MatchData (un tableau par type d'objet)."""
    inputs = inputs or AnalysisInputs()
    video = VideoInfo.read(predictions_csv, fps)
    preds = pd.read_csv(predictions_csv)
    return MatchData(
        video=video,
        ball=_ball_table(preds[preds["model"] == inputs.ball], video),
        players=_players_table(preds[preds["model"] == inputs.players]),
        gestures=_gestures_table(preds[preds["model"] == inputs.gestures]),
        court=court or CourtCalibrations(),
    )


def _ball_table(rows: pd.DataFrame, video: VideoInfo) -> pd.DataFrame:
    """Une ligne par frame, même sans détection (visible=0) : les règles de jeu en ont besoin."""
    points = (
        rows[rows["kind"] == "point"].sort_values("score").drop_duplicates("frame", keep="last")
    )
    ball = pd.DataFrame({"frame": np.arange(video.n_frames)})
    ball = ball.merge(
        points[["frame", "x1", "y1", "score"]].rename(columns={"x1": "x", "y1": "y"}),
        on="frame",
        how="left",
    )
    ball["visible"] = ball["x"].notna().astype(int)
    ball["score"] = ball["score"].fillna(0.0)
    ball["time_s"] = ball["frame"] / video.fps
    return ball[BALL_COLUMNS]


def _players_table(rows: pd.DataFrame) -> pd.DataFrame:
    boxes = rows[rows["kind"] == "box"]
    players = boxes[["frame", "track_id", "x1", "y1", "x2", "y2", "score"]].copy()
    players["track_id"] = players["track_id"].astype("Int64")
    # Point de contact au sol : bas-centre de la boîte (c'est lui qu'on projette sur le terrain).
    players["foot_x"] = (players["x1"] + players["x2"]) / 2
    players["foot_y"] = players["y2"]
    return players.reset_index(drop=True)[PLAYER_COLUMNS]


def _gestures_table(rows: pd.DataFrame) -> pd.DataFrame:
    boxes = rows[rows["kind"] == "box"]
    return boxes[GESTURE_COLUMNS].reset_index(drop=True)
