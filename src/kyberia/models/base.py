"""Interface commune à tous les modèles.

Un modèle sait : s'entraîner à partir d'une config, et prédire sur des frames.
Le reste du projet (CLI, pipelines, export) ne connaît que cette interface,
donc YOLO, TrackNet ou un futur modèle sont interchangeables.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from itertools import batched
from pathlib import Path

from kyberia.core.config import DataConfig, ModelConfig, TrainConfig
from kyberia.core.registry import MODELS
from kyberia.core.types import Frame, Prediction


class VisionModel(ABC):
    def __init__(self, weights: str | None = None) -> None:
        self.weights = weights

    @abstractmethod
    def train(self, data: DataConfig, train: TrainConfig, run_dir: Path) -> Path:
        """Entraîne / fine-tune. Renvoie le chemin des meilleurs poids."""

    @abstractmethod
    def predict(self, frames: Sequence[Frame]) -> list[Prediction]:
        """Une Prediction par frame, dans le même ordre."""

    def predict_stream(
        self, frames: Iterable[Frame], batch_size: int = 8
    ) -> Iterator[tuple[Frame, Prediction]]:
        """Prédiction en flux. À surcharger si le modèle a besoin d'un contexte temporel."""
        for batch in batched(frames, batch_size, strict=False):
            yield from zip(batch, self.predict(batch), strict=True)


def build_model(cfg: ModelConfig) -> VisionModel:
    """Instancie le modèle. `weights: hf://...` est d'abord téléchargé (voir hub/weights.py)."""
    from kyberia.hub.weights import resolve_weights

    return MODELS.build(cfg.name, weights=resolve_weights(cfg.weights), **cfg.params)
