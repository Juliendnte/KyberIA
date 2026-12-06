import cv2

from kyberia.core.registry import STEPS
from kyberia.core.types import Frame
from kyberia.pipelines.base import FrameStep

_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207)]


@STEPS.register("draw_predictions")
class DrawPredictions(FrameStep):
    """Dessine boîtes et points sur une copie de l'image (debug / démo)."""

    def __init__(self, point_radius: int = 6, thickness: int = 2) -> None:
        self.point_radius, self.thickness = point_radius, thickness

    def process(self, frame: Frame) -> Frame:
        image = frame.image.copy()
        for i, pred in enumerate(frame.predictions.values()):
            color = _PALETTE[i % len(_PALETTE)]
            for d in pred.detections:
                x1, y1, x2, y2 = map(int, d.xyxy)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, self.thickness)
                label = f"{d.class_name or d.class_id} {d.score:.2f}"
                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            for p in pred.points:
                cv2.circle(image, (int(p.x), int(p.y)), self.point_radius, color, -1)
        frame.image = image
        return frame
