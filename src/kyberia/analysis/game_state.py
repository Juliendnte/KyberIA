"""Découpage du match en échanges (JEU) et temps morts (NON_JEU), à partir du ballon seul.

Repris de l'ancien `worker/game_state.py`, avec deux changements :
- les règles sont rétroactives : une absence de 2 s rend NON_JEU toute la plage d'absence,
  pas seulement ce qui suit le seuil (possible car on analyse après le match) ;
- un échange doit durer au moins `min_rally_s` (« jeu si balle détectée plus de 3 s »,
  réunion avec Lionel), sinon il est requalifié NON_JEU.

Règles NON_JEU (une seule suffit), chacune sur une plage d'au moins `*_s` secondes :
  absence     balle non détectée
  statique    balle détectée mais immobile (ballon tenu, au sol)
  confiance   score de détection sous `min_score`
"""

import numpy as np
import pandas as pd

from kyberia.analysis.base import AnalysisStep, long_runs, runs
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS

JEU, NON_JEU = "JEU", "NON_JEU"


@ANALYZERS.register("game_state")
class GameState(AnalysisStep):
    """Ajoute game_state, state_reason, rally_id à `ball` et produit le tableau `rallies`."""

    requires = ("ball",)
    produces = ("rallies",)

    def __init__(
        self,
        absence_s: float = 2.0,
        static_s: float = 2.0,
        static_move_px: float = 30.0,
        low_score_s: float = 2.0,
        min_score: float = 0.5,
        min_rally_s: float = 3.0,
    ) -> None:
        self.absence_s, self.static_s, self.static_move_px = absence_s, static_s, static_move_px
        self.low_score_s, self.min_score, self.min_rally_s = low_score_s, min_score, min_rally_s

    def run(self, match: MatchData) -> None:
        ball, fps = match.ball, match.video.fps
        frames = lambda seconds: max(1, round(seconds * fps))  # noqa: E731

        visible = ball["visible"].to_numpy(dtype=bool)
        x, y = ball["x"].to_numpy(), ball["y"].to_numpy()
        # Déplacement depuis la dernière position connue (NaN propagés par ffill).
        last_x, last_y = pd.Series(x).ffill().shift(), pd.Series(y).ffill().shift()
        move = np.hypot(x - last_x.to_numpy(), y - last_y.to_numpy())
        static = visible & (move < self.static_move_px)

        reasons = np.full(len(ball), "", dtype=object)
        # Ordre = priorité du motif affiché quand plusieurs règles s'appliquent.
        for name, mask in (
            (
                "confiance_faible",
                long_runs(ball["score"].to_numpy() < self.min_score, frames(self.low_score_s)),
            ),
            ("balle_statique", long_runs(static, frames(self.static_s))),
            ("absence_prolongee", long_runs(~visible, frames(self.absence_s))),
        ):
            reasons[mask] = name

        play = reasons == ""
        rally_id = np.full(len(ball), -1)
        rallies = []
        for start, end in runs(play):
            if end - start < frames(self.min_rally_s):
                reasons[start:end] = "echange_trop_court"
                continue
            rid = len(rallies)
            rally_id[start:end] = rid
            rallies.append(
                {
                    "rally_id": rid,
                    "start_frame": start,
                    "end_frame": end - 1,
                    "start_s": start / fps,
                    "end_s": (end - 1) / fps,
                    "duration_s": (end - start) / fps,
                }
            )

        ball["game_state"] = np.where(rally_id >= 0, JEU, NON_JEU)
        ball["state_reason"] = reasons
        ball["rally_id"] = rally_id
        match.tables["rallies"] = pd.DataFrame(
            rallies,
            columns=["rally_id", "start_frame", "end_frame", "start_s", "end_s", "duration_s"],
        )
