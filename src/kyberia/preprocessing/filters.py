"""Filtres : suppriment des frames inutiles avant annotation ou entraînement."""

import cv2
import numpy as np

from kyberia.core.registry import STEPS
from kyberia.core.types import Frame
from kyberia.pipelines.base import FrameStep


@STEPS.register("blur_filter")
class BlurFilter(FrameStep):
    """Supprime les frames floues (variance du laplacien sous le seuil)."""

    def __init__(self, min_sharpness: float = 100.0) -> None:
        self.min_sharpness = min_sharpness

    def process(self, frame: Frame) -> Frame | None:
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        frame.meta["sharpness"] = sharpness
        return frame if sharpness >= self.min_sharpness else None


@STEPS.register("deduplicate")
class Deduplicate(FrameStep):
    """Supprime les frames quasi identiques à la dernière frame gardée."""

    def __init__(self, min_diff: float = 4.0, thumb_size: int = 64) -> None:
        self.min_diff = min_diff
        self.thumb_size = thumb_size
        self._last: np.ndarray | None = None

    def process(self, frame: Frame) -> Frame | None:
        thumb = cv2.resize(frame.image, (self.thumb_size, self.thumb_size)).astype(np.float32)
        if self._last is not None and float(np.abs(thumb - self._last).mean()) < self.min_diff:
            return None
        self._last = thumb
        return frame
