"""Actions : à chaque contact, QUI (quel joueur suivi, à quel poste/zone) et QUOI (quel geste).

- Joueur : la boîte de joueur la plus proche du ballon dans ±`player_window_frames`
  autour du contact (la date du contact est à une ou deux frames près), distance
  point-rectangle (0 si le ballon est dans la boîte), dans la limite de
  `max_player_dist_px`. Sa zone vient de `court_projection`.
- Geste : la détection de geste de meilleur score dans ±`gesture_window_s` autour du
  contact, qui recouvre le joueur retenu (IoU >= `min_gesture_iou`) ou, sans joueur,
  qui contient le ballon. `gesture_labels` renomme les classes du modèle (les poids
  `best_lionel.pt` utilisent par ex. `player.serve`) vers le vocabulaire du projet.

Le tableau `actions` est LE tableau que l'utilisateur corrige à la main : colonnes
`gesture`, `zone`, `complex`, `outcome` (gagne / perdu / suite). Les stats se
recalculent ensuite avec `kyberia restats <dossier>`.
"""

import numpy as np
import pandas as pd

from kyberia.analysis.base import AnalysisStep
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS

ACTION_COLUMNS = [
    "action_id", "contact_id", "rally_id", "frame", "time_s",
    "track_id", "side", "zone", "court_x", "court_y",
    "gesture", "gesture_score", "complex", "outcome",
]  # fmt: skip


def box_distance(px: float, py: float, boxes: np.ndarray) -> np.ndarray:
    """Distance d'un point à des rectangles (N, 4) x1y1x2y2 ; 0 à l'intérieur."""
    dx = np.maximum(np.maximum(boxes[:, 0] - px, 0), px - boxes[:, 2])
    dy = np.maximum(np.maximum(boxes[:, 1] - py, 0), py - boxes[:, 3])
    return np.hypot(dx, dy)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    iy = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = ix * iy
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return inter / np.maximum(area(box) + area(boxes) - inter, 1e-9)


@ANALYZERS.register("assign_actions")
class AssignActions(AnalysisStep):
    requires = ("contacts", "players", "gestures")
    produces = ("actions",)

    def __init__(
        self,
        max_player_dist_px: float = 80.0,
        player_window_frames: int = 2,
        gesture_window_s: float = 0.3,
        min_gesture_iou: float = 0.3,
        gesture_labels: dict[str, str] | None = None,
    ) -> None:
        self.max_dist, self.player_window = max_player_dist_px, player_window_frames
        self.window_s, self.min_iou = gesture_window_s, min_gesture_iou
        self.gesture_labels = gesture_labels or {}

    def run(self, match: MatchData) -> None:
        contacts, players, gestures = match.table("contacts"), match.players, match.gestures
        p_frames = players["frame"].to_numpy()
        p_boxes = players[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
        window = round(self.window_s * match.video.fps)
        g_frames = gestures["frame"].to_numpy()
        g_boxes = gestures[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)

        rows = []
        for c in contacts.itertuples(index=False):
            row = {
                "contact_id": c.contact_id,
                "rally_id": c.rally_id,
                "frame": c.frame,
                "time_s": c.time_s,
                "track_id": pd.NA,
                "side": "",
                "zone": 0,
                "court_x": np.nan,
                "court_y": np.nan,
                "gesture": "",
                "gesture_score": np.nan,
                "complex": "",
                "outcome": "",
            }
            player_box = None
            candidates = np.flatnonzero(np.abs(p_frames - c.frame) <= self.player_window)
            if len(candidates) and not np.isnan(c.x):
                # Distance au ballon, puis écart en frames pour départager.
                dist = box_distance(c.x, c.y, p_boxes[candidates])
                order = np.lexsort((np.abs(p_frames[candidates] - c.frame), dist))
                best = candidates[order[0]]
                if dist[order[0]] <= self.max_dist:
                    p = players.iloc[best]
                    player_box = p_boxes[best]
                    row |= {
                        k: p.get(k, row[k])
                        for k in ("track_id", "side", "zone", "court_x", "court_y")
                    }

            near = np.flatnonzero(np.abs(g_frames - c.frame) <= window)
            if len(near):
                if player_box is not None:
                    ok = near[iou(player_box, g_boxes[near]) >= self.min_iou]
                elif not np.isnan(c.x):
                    ok = near[box_distance(c.x, c.y, g_boxes[near]) == 0]
                else:
                    ok = near[:0]
                if len(ok):
                    g = gestures.iloc[ok[np.argmax(gestures["score"].to_numpy()[ok])]]
                    row["gesture"] = self.gesture_labels.get(str(g["label"]), str(g["label"]))
                    row["gesture_score"] = float(g["score"])
            rows.append(row)

        actions = pd.DataFrame(rows, columns=ACTION_COLUMNS[1:])
        actions.insert(0, "action_id", np.arange(len(actions)))
        match.tables["actions"] = actions
