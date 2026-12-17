"""Wrapper Ultralytics YOLO (détection, segmentation, pose).

Le dataset suit le format Ultralytics : `data.path` pointe vers un dataset.yaml
(voir configs/datasets/players.yaml).
"""

import re
from collections import defaultdict
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import yaml

from kyberia.core.config import DataConfig, TrainConfig
from kyberia.core.registry import MODELS
from kyberia.core.types import Detection, Frame, Prediction
from kyberia.models.base import VisionModel

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sample_by_video(images: Sequence[Path], stride: int) -> list[Path]:
    """Garde une image sur `stride` dans CHAQUE vidéo (noms `<vidéo>_<frame>.jpg`).

    À préférer à l'option `fraction` d'Ultralytics, qui prend les premiers fichiers par
    ordre alphabétique : à 10 %, toutes les images viendraient du même match.
    """
    if not isinstance(stride, int) or stride < 1:
        raise ValueError(f"train_stride doit être un entier >= 1, reçu {stride!r}")
    by_video: dict[str, list[Path]] = defaultdict(list)
    for image in sorted(images):
        by_video[re.sub(r"_\d+$", "", image.stem)].append(image)
    return [image for video in by_video.values() for image in video[::stride]]


@MODELS.register("yolo")
class YoloModel(VisionModel):
    def __init__(
        self,
        weights: str | None = None,
        base: str = "yolo11n.pt",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        classes: list[int] | None = None,
        tracker: str | None = None,
    ) -> None:
        """`tracker` (ex. `bytetrack.yaml`) active le suivi : chaque Detection reçoit un
        `track_id` stable d'une frame à l'autre. Les frames doivent arriver dans l'ordre."""
        super().__init__(weights)
        self.base, self.imgsz, self.conf, self.iou, self.classes = base, imgsz, conf, iou, classes
        self.tracker = tracker

    @cached_property
    def net(self):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("ultralytics manquant : `uv sync --extra yolo`") from e
        return YOLO(self.weights or self.base)

    @staticmethod
    def _resolve_dataset_yaml(dataset_yaml: str, run_dir: Path, train_stride: int = 1) -> str:
        """Rend `path` absolu (relatif au yaml) et copie le yaml résolu dans le run.

        Si `train_stride` > 1, l'entraînement lit une liste d'images échantillonnées, gardée
        dans le run (`train.txt`). Validation et test restent complets.
        """
        src = Path(dataset_yaml).resolve()
        spec = yaml.safe_load(src.read_text(encoding="utf-8"))
        root = Path(spec.get("path", "."))
        spec["path"] = str(root if root.is_absolute() else (src.parent / root).resolve())
        if train_stride != 1:
            folder = Path(spec["path"]) / spec["train"]
            images = [p for p in folder.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
            if not images:
                raise FileNotFoundError(f"Aucune image d'entraînement dans {folder}")
            listing = (run_dir / "train.txt").resolve()
            kept = sample_by_video(images, train_stride)
            listing.write_text("".join(f"{p}\n" for p in kept), encoding="utf-8")
            spec["train"] = str(listing)
        out = run_dir / "dataset.yaml"
        out.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return str(out)

    def train(self, data: DataConfig, train: TrainConfig, run_dir: Path) -> Path:
        self.net.train(
            data=self._resolve_dataset_yaml(data.path, run_dir, **data.params),
            epochs=train.epochs,
            batch=train.batch_size,
            lr0=train.lr,
            imgsz=self.imgsz,
            device=None if train.device == "auto" else train.device,
            seed=train.seed,
            workers=train.num_workers,
            project=str(run_dir.resolve()),
            name="yolo",
            exist_ok=True,
            **train.extra,  # ex. augmentations : mosaic, hsv_h, fliplr, freeze...
        )
        return Path(self.net.trainer.best)

    def predict(self, frames: Sequence[Frame]) -> list[Prediction]:
        options = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, classes=self.classes)
        images = [f.image for f in frames]
        if self.tracker:
            # persist=True : le tracker garde son état entre deux batchs.
            results = self.net.track(
                images, persist=True, tracker=self.tracker, verbose=False, **options
            )
        else:
            results = self.net.predict(images, verbose=False, **options)
        predictions = []
        for r in results:
            boxes = r.boxes
            ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
            dets = [
                Detection(
                    xyxy=tuple(map(float, xyxy)),
                    score=float(score),
                    class_id=int(cls),
                    class_name=r.names.get(int(cls), ""),
                    track_id=track_id,
                )
                for xyxy, score, cls, track_id in zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy(),
                    ids,
                    strict=True,
                )
            ]
            predictions.append(Prediction(detections=dets))
        return predictions
