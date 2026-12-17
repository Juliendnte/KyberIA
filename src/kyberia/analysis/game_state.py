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

        apply_rallies(match, reasons == "", reasons, frames(self.min_rally_s))


def apply_rallies(match: MatchData, play: np.ndarray, reasons: np.ndarray, min_frames: int) -> None:
    """Plages de `play` -> échanges numérotés ; celles de moins de `min_frames` sont NON_JEU.

    Écrit game_state, state_reason, rally_id dans `match.ball` et le tableau `rallies`.
    """
    ball, fps = match.ball, match.video.fps
    rally_id = np.full(len(ball), -1)
    rallies = []
    for start, end in runs(play):
        if end - start < min_frames:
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


@ANALYZERS.register("game_state_model")
class GameStateModel(AnalysisStep):
    """JEU / NON_JEU par un classifieur appris sur les échanges DataVolley.

    Entraînement : scripts/train_game_state.py. Le modèle donne une probabilité de JEU par
    frame à partir de la trajectoire du ballon (analysis/rally_features.py) ; on la lisse,
    on la seuille, puis on bouche les courtes coupures et on retire les échanges trop courts.
    Mêmes sorties que `game_state`.
    """

    requires = ("ball",)
    produces = ("rallies",)

    def __init__(
        self,
        model: str,
        threshold: float = 0.5,
        smooth_s: float = 1.0,
        max_gap_s: float = 3.0,
        min_rally_s: float = 1.5,
    ) -> None:
        self.model_ref, self.threshold, self.smooth_s = model, threshold, smooth_s
        self.max_gap_s, self.min_rally_s = max_gap_s, min_rally_s

    def probabilities(self, match: MatchData) -> np.ndarray:
        import joblib

        from kyberia.analysis.rally_features import ball_features
        from kyberia.hub.weights import resolve_weights

        bundle = joblib.load(resolve_weights(self.model_ref))
        v = match.video
        feats = ball_features(match.ball, v.fps, v.width, v.height, bundle["windows_s"])
        proba = bundle["model"].predict_proba(feats[bundle["features"]])[:, 1]
        n = max(1, round(self.smooth_s * v.fps))
        return pd.Series(proba).rolling(n, center=True, min_periods=1).mean().to_numpy()

    def run(self, match: MatchData) -> None:
        self.apply(match, self.probabilities(match))

    def apply(self, match: MatchData, proba: np.ndarray) -> None:
        """Probabilités lissées -> échanges (séparé de `run` pour régler le seuil sans
        recalculer le modèle, voir scripts/train_game_state.py)."""
        fps = match.video.fps
        play = proba >= self.threshold
        # Une coupure de moins de max_gap_s au milieu du jeu (ballon caché, hésitation du
        # modèle) n'est pas une fin d'échange : deux échanges sont séparés d'au moins 13 s.
        for start, end in runs(~play):
            if start > 0 and end < len(play) and end - start < round(self.max_gap_s * fps):
                play[start:end] = True
        reasons = np.where(play, "", "modele").astype(object)
        match.ball["game_proba"] = proba
        apply_rallies(match, play, reasons, max(1, round(self.min_rally_s * fps)))
