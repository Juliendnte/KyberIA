"""Moteur d'analyse : une suite d'étapes qui enrichissent un `MatchData`.

Contrairement aux pipelines de frames (en flux, frame par frame), l'analyse travaille
sur le match ENTIER : on est en post-match, donc une règle peut regarder le futur
(« la balle reste absente 2 s » se décide après coup, pas au fil de l'eau).

Chaque étape déclare ce dont elle a besoin (`requires`) et ce qu'elle produit
(`produces`) : une config où les étapes sont dans le mauvais ordre échoue au
chargement, pas au milieu d'un match de deux heures.
"""

import time
from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from kyberia.analysis.match import MatchData
from kyberia.core.config import AnalysisConfig
from kyberia.core.registry import ANALYZERS
from kyberia.utils.logging import get_logger

log = get_logger(__name__)

INPUT_TABLES = ("ball", "players", "gestures")


class AnalysisStep(ABC):
    requires: ClassVar[tuple[str, ...]] = ()  # tableaux lus (entrées ou produits avant)
    produces: ClassVar[tuple[str, ...]] = ()  # tableaux créés dans match.tables

    @abstractmethod
    def run(self, match: MatchData) -> None:
        """Enrichit `match` sur place (colonnes ajoutées et/ou nouveaux tableaux)."""


class AnalysisPipeline:
    def __init__(self, steps: list[AnalysisStep], name: str = "analysis") -> None:
        self.name, self.steps = name, steps
        self._check_order()

    @classmethod
    def from_config(cls, cfg: AnalysisConfig) -> "AnalysisPipeline":
        return cls([ANALYZERS.build(s.name, **s.params) for s in cfg.steps], name=cfg.name)

    def _check_order(self, available: tuple[str, ...] = INPUT_TABLES) -> None:
        known = set(available)
        for step in self.steps:
            missing = set(step.requires) - known
            if missing:
                raise ValueError(
                    f"[{self.name}] {type(step).__name__} a besoin de {sorted(missing)} : "
                    "ajouter avant lui l'étape qui les produit."
                )
            known |= set(step.produces)

    def run(self, match: MatchData) -> MatchData:
        for step in self.steps:
            start = time.perf_counter()
            step.run(match)
            log.info("[%s] %s : %.2fs", self.name, type(step).__name__, time.perf_counter() - start)
        return match


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Plages contiguës où `mask` est vrai : [(début, fin_exclue), ...]."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(m.astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def long_runs(mask: np.ndarray, min_length: int) -> np.ndarray:
    """Masque des seules plages de `mask` longues d'au moins `min_length`."""
    out = np.zeros(len(mask), dtype=bool)
    for start, end in runs(mask):
        if end - start >= min_length:
            out[start:end] = True
    return out
