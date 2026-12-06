"""Statistiques post-match de l'équipe filmée, PAR POSTE (zone), jamais par joueur.

`stats` : une ligne par (complexe, zone, geste) avec le nombre d'actions et, quand
`outcome` a été renseigné (à la main pour l'instant), gagné / perdu / suite.
`summary` : indicateurs du match (échanges, temps de jeu effectif, actions).
"""

import pandas as pd

from kyberia.analysis.base import AnalysisStep
from kyberia.analysis.court import NEAR
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS

OUTCOMES = ("gagne", "perdu", "suite")
STATS_COLUMNS = ["complex", "zone", "gesture", "n", *(f"n_{o}" for o in OUTCOMES)]


def compute_stats(actions: pd.DataFrame, filmed_only: bool = True) -> pd.DataFrame:
    df = actions[actions["side"] == NEAR] if filmed_only else actions
    if df.empty:
        return pd.DataFrame(columns=STATS_COLUMNS)
    # Colonnes texte relues d'un CSV corrigé à la main : vides -> NaN -> "".
    text = lambda col: df[col].astype("string").fillna("").astype(str)  # noqa: E731
    df = df.assign(complex=text("complex"), gesture=text("gesture"), outcome=text("outcome"))
    keys = ["complex", "zone", "gesture"]
    stats = df.groupby(keys).size().rename("n").to_frame()
    for o in OUTCOMES:
        stats[f"n_{o}"] = df[df["outcome"] == o].groupby(keys).size()
    return stats.fillna(0).astype(int).reset_index()[STATS_COLUMNS]


def compute_summary(match: MatchData) -> pd.DataFrame:
    rallies = match.tables.get("rallies", pd.DataFrame(columns=["duration_s"]))
    actions = match.tables.get("actions", pd.DataFrame(columns=["side"]))
    rows = {
        "duree_video_s": match.video.n_frames / match.video.fps,
        "n_echanges": len(rallies),
        "temps_jeu_effectif_s": float(rallies["duration_s"].sum()),
        "n_actions": len(actions),
        "n_actions_equipe_filmee": int((actions["side"] == NEAR).sum()),
    }
    return pd.DataFrame({"indicateur": list(rows), "valeur": list(rows.values())})


@ANALYZERS.register("stats")
class Stats(AnalysisStep):
    requires = ("actions",)
    produces = ("stats", "summary")

    def __init__(self, filmed_team_only: bool = True) -> None:
        self.filmed_only = filmed_team_only

    def run(self, match: MatchData) -> None:
        match.tables["stats"] = compute_stats(match.table("actions"), self.filmed_only)
        match.tables["summary"] = compute_summary(match)
