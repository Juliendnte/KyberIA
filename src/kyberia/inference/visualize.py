from typing import Literal

import cv2

from kyberia.core.registry import STEPS
from kyberia.core.types import Frame
from kyberia.pipelines.base import FrameStep

_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207)]
# Une couleur bien distincte par classe (BGR) : 11 gestes côte à côte doivent se distinguer.
_CLASS_PALETTE = [
    (75, 25, 230),  # rouge
    (75, 180, 60),  # vert
    (25, 225, 255),  # jaune
    (200, 130, 0),  # bleu
    (48, 130, 245),  # orange
    (180, 30, 145),  # violet
    (240, 240, 70),  # cyan
    (230, 50, 240),  # magenta
    (60, 245, 210),  # citron vert
    (212, 190, 250),  # rose
    (128, 128, 0),  # bleu canard
    (40, 110, 170),  # brun
]


@STEPS.register("draw_predictions")
class DrawPredictions(FrameStep):
    """Dessine boîtes et points sur une copie de l'image (debug / démo).

    `color_by: class` donne une couleur par classe (lecture d'un seul modèle à plusieurs
    classes, ex. les gestes) ; `model` (défaut) une couleur par modèle.
    `frame_info` affiche le numéro de frame et l'instant, pour retrouver une image précise.
    """

    def __init__(
        self,
        point_radius: int = 6,
        thickness: int = 2,
        color_by: Literal["model", "class"] = "model",
        font_scale: float = 0.5,
        frame_info: bool = False,
    ) -> None:
        if color_by not in ("model", "class"):
            raise ValueError(f"color_by doit valoir 'model' ou 'class', reçu {color_by!r}")
        self.point_radius, self.thickness = point_radius, thickness
        self.color_by, self.font_scale, self.frame_info = color_by, font_scale, frame_info

    def _label(self, image, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        """Texte sur fond de la couleur de la boîte : lisible sur le parquet comme le public."""
        font, weight = cv2.FONT_HERSHEY_SIMPLEX, max(1, round(self.font_scale * 2))
        (w, h), base = cv2.getTextSize(text, font, self.font_scale, weight)
        top = max(y - h - base - 4, 0)
        cv2.rectangle(image, (x, top), (x + w + 4, top + h + base + 4), color, -1)
        cv2.putText(
            image, text, (x + 2, top + h + 2), font, self.font_scale, (0, 0, 0), weight, cv2.LINE_AA
        )

    def process(self, frame: Frame) -> Frame:
        image = frame.image.copy()
        for i, pred in enumerate(frame.predictions.values()):
            model_color = _PALETTE[i % len(_PALETTE)]
            for d in pred.detections:
                color = (
                    _CLASS_PALETTE[d.class_id % len(_CLASS_PALETTE)]
                    if self.color_by == "class"
                    else model_color
                )
                x1, y1, x2, y2 = map(int, d.xyxy)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, self.thickness)
                self._label(image, f"{d.class_name or d.class_id} {d.score:.2f}", x1, y1, color)
            for p in pred.points:
                cv2.circle(image, (int(p.x), int(p.y)), self.point_radius, model_color, -1)
        if self.frame_info:
            text = f"frame {frame.index}"
            if frame.timestamp is not None:
                s = int(frame.timestamp)
                text += f"  {s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
            self._label(image, text, 10, 10 + int(30 * self.font_scale), (255, 255, 255))
        frame.image = image
        return frame
