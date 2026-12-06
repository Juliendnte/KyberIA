from collections.abc import Iterable, Iterator
from typing import Any

from kyberia.core.config import ModelConfig
from kyberia.core.registry import STEPS
from kyberia.core.types import Frame
from kyberia.models.base import build_model
from kyberia.pipelines.base import Step


@STEPS.register("infer")
class Infer(Step):
    """Applique un modèle et range le résultat dans frame.predictions[key].

    Plusieurs étapes `infer` peuvent se suivre (ex. YOLO joueurs puis TrackNet balle).
    """

    def __init__(self, model: dict[str, Any], key: str | None = None, batch_size: int = 8) -> None:
        cfg = ModelConfig.model_validate(model)
        self.model = build_model(cfg)
        self.key = key or cfg.name
        self.batch_size = batch_size

    def __call__(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        for frame, prediction in self.model.predict_stream(frames, self.batch_size):
            frame.predictions[self.key] = prediction
            yield frame
