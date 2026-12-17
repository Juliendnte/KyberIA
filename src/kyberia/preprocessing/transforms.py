import cv2

from kyberia.core.registry import STEPS
from kyberia.core.types import Frame
from kyberia.pipelines.base import FrameStep


@STEPS.register("resize")
class Resize(FrameStep):
    def __init__(self, width: int, height: int) -> None:
        self.size = (width, height)

    def process(self, frame: Frame) -> Frame:
        h, w = frame.image.shape[:2]
        frame.meta.setdefault("original_size", (w, h))
        frame.image = cv2.resize(frame.image, self.size, interpolation=cv2.INTER_AREA)
        return frame


@STEPS.register("crop")
class Crop(FrameStep):
    """Recadre sur une zone d'intérêt (ex. le terrain). Coordonnées en pixels."""

    def __init__(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.box = (x1, y1, x2, y2)

    def process(self, frame: Frame) -> Frame:
        x1, y1, x2, y2 = self.box
        frame.image = frame.image[y1:y2, x1:x2]
        frame.meta["crop_offset"] = (x1, y1)
        return frame
