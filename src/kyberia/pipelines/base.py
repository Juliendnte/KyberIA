"""Briques de base des pipelines.

Un pipeline = une `Source` (produit des Frame) suivie d'une liste de `Step`.
Tout est en flux (générateurs) : une vidéo de 2h ne tient jamais en mémoire.

Le même mécanisme sert au prétraitement (extraction, filtrage, resize, export
dataset) ET à l'inférence (l'étape `infer` appelle un modèle).
"""

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator

from kyberia.core.config import PipelineConfig
from kyberia.core.registry import SOURCES, STEPS
from kyberia.core.types import Frame
from kyberia.utils.logging import get_logger

log = get_logger(__name__)


class Source(ABC):
    """Produit des frames (vidéo, dossier d'images, flux caméra...)."""

    @abstractmethod
    def __iter__(self) -> Iterator[Frame]: ...


class Step(ABC):
    """Transforme un flux de frames. Peut filtrer, regrouper, écrire sur disque..."""

    @abstractmethod
    def __call__(self, frames: Iterable[Frame]) -> Iterator[Frame]: ...


class FrameStep(Step):
    """Étape qui traite les frames une par une. Renvoyer None supprime la frame."""

    def __call__(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        for frame in frames:
            out = self.process(frame)
            if out is not None:
                yield out

    @abstractmethod
    def process(self, frame: Frame) -> Frame | None: ...


class Pipeline:
    def __init__(self, source: Source, steps: list[Step], name: str = "pipeline") -> None:
        self.name = name
        self.source = source
        self.steps = steps

    @classmethod
    def from_config(cls, cfg: PipelineConfig) -> "Pipeline":
        source = SOURCES.build(cfg.source.name, **cfg.source.params)
        steps = [STEPS.build(s.name, **s.params) for s in cfg.steps]
        return cls(source, steps, name=cfg.name)

    def __iter__(self) -> Iterator[Frame]:
        stream: Iterable[Frame] = iter(self.source)
        for step in self.steps:
            stream = step(stream)
        yield from stream

    def run(self, log_every: int = 500) -> int:
        """Consomme tout le flux. Renvoie le nombre de frames sorties."""
        start, count = time.perf_counter(), 0
        for count, _ in enumerate(self, start=1):
            if count % log_every == 0:
                log.info("[%s] %d frames traitées", self.name, count)
        log.info("[%s] terminé : %d frames en %.1fs", self.name, count, time.perf_counter() - start)
        return count
