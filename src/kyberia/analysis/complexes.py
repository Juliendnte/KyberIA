"""Complexes de jeu (K0 à K5) des actions de l'équipe filmée.

    K0 service · K1 réception (side-out) · K2 défense 1 (après notre service)
    K3 défense N (défenses suivantes) · K4 soutien d'attaque · K5 relance (balle facile)

Baseline à règles, sur la séquence des possessions d'un échange (actions consécutives
du même côté = une possession ; côté inconnu = rattaché à la possession en cours) :
- 1re possession de l'échange : la nôtre -> K0 ; sinon l'adversaire sert ;
- notre 1re possession après un service adverse -> K1 ;
- notre 1re possession défensive après notre service -> K2 ; les suivantes -> K3 ;
- `gesture_complexes` force un complexe d'après le geste (ex. `defense_freeball: K5`,
  `defense_assist: K4`), parce que K4 / K5 ne se déduisent pas de l'ordre des possessions.

Limite connue : l'équipe adverse (loin de la caméra) est mal détectée, donc son côté est
souvent inconnu. Les règles sont volontairement simples, à valider avec Lionel.
"""

import pandas as pd

from kyberia.analysis.base import AnalysisStep
from kyberia.analysis.court import NEAR
from kyberia.analysis.match import MatchData
from kyberia.core.registry import ANALYZERS


def possessions(sides: list[str]) -> list[int]:
    """Numéro de possession de chaque action ; un côté vide prolonge la possession en cours."""
    out, current, last_side = [], -1, None
    for side in sides:
        if current < 0 or (side and side != last_side):
            current += 1
            last_side = side or last_side
        out.append(current)
    return out


def complexes_for_rally(sides: list[str]) -> list[str]:
    poss = possessions(sides)
    side_of: dict[int, str] = {}
    for p, s in zip(poss, sides, strict=True):
        if s and p not in side_of:
            side_of[p] = s
    we_served = side_of.get(0) == NEAR

    labels: dict[int, str] = {}
    ours = [p for p in sorted(set(poss)) if side_of.get(p) == NEAR]
    for rank, p in enumerate(ours):
        if p == 0:
            labels[p] = "K0"
        elif not we_served and rank == 0:
            labels[p] = "K1"
        elif we_served and rank == 1:
            labels[p] = "K2"
        else:
            labels[p] = "K3"
    return [labels.get(p, "") for p in poss]


@ANALYZERS.register("complexes")
class Complexes(AnalysisStep):
    requires = ("actions",)

    def __init__(self, gesture_complexes: dict[str, str] | None = None) -> None:
        self.gesture_complexes = gesture_complexes or {}

    def run(self, match: MatchData) -> None:
        actions = match.table("actions").sort_values("frame")
        result = pd.Series("", index=actions.index, dtype=object)
        for _, rally in actions[actions["rally_id"] >= 0].groupby("rally_id"):
            sides = rally["side"].fillna("").astype(str).tolist()
            result.loc[rally.index] = complexes_for_rally(sides)
        forced = actions["gesture"].map(self.gesture_complexes)
        result = forced.where(forced.notna() & (actions["side"] == NEAR), result)
        actions["complex"] = result
        match.tables["actions"] = actions.sort_index()
