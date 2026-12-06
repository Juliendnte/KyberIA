"""Étapes qui écrivent sur disque. Elles laissent passer les frames (chaînables)."""

import csv
from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2

from kyberia.core.registry import STEPS
from kyberia.core.types import Frame
from kyberia.pipelines.base import FrameStep, Step


@STEPS.register("save_frames")
class SaveFrames(FrameStep):
    def __init__(self, output_dir: str, pattern: str = "{stem}_{index:06d}.jpg") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pattern = pattern

    def process(self, frame: Frame) -> Frame:
        name = self.pattern.format(stem=Path(frame.source).stem, index=frame.index)
        path = self.output_dir / name
        cv2.imwrite(str(path), frame.image)
        frame.meta["saved_path"] = str(path)
        return frame


@STEPS.register("write_video")
class WriteVideo(Step):
    def __init__(self, path: str, fps: float | None = None, codec: str = "mp4v") -> None:
        self.path, self.fps, self.codec = Path(path), fps, codec

    def __call__(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        try:
            for frame in frames:
                if writer is None:
                    h, w = frame.image.shape[:2]
                    fps = self.fps or frame.meta.get("fps") or 30.0
                    fourcc = cv2.VideoWriter_fourcc(*self.codec)
                    writer = cv2.VideoWriter(str(self.path), fourcc, fps, (w, h))
                writer.write(frame.image)
                yield frame
        finally:
            if writer is not None:
                writer.release()


@STEPS.register("export_predictions_csv")
class ExportPredictionsCsv(Step):
    """Une ligne par détection / point, tous modèles confondus."""

    FIELDS = ("source", "frame", "model", "kind", "label", "score", "x1", "y1", "x2", "y2")

    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def __call__(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDS)
            writer.writeheader()
            for frame in frames:
                base = {"source": frame.source, "frame": frame.index}
                for model, pred in frame.predictions.items():
                    for d in pred.detections:
                        x1, y1, x2, y2 = d.xyxy
                        writer.writerow(
                            base
                            | {
                                "model": model,
                                "kind": "box",
                                "label": d.class_name or d.class_id,
                                "score": d.score,
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                            }
                        )
                    for p in pred.points:
                        writer.writerow(
                            base
                            | {
                                "model": model,
                                "kind": "point",
                                "label": p.label,
                                "score": p.score,
                                "x1": p.x,
                                "y1": p.y,
                            }
                        )
                yield frame
