from collections.abc import Iterator
from pathlib import Path

import cv2

from kyberia.core.registry import SOURCES
from kyberia.core.types import Frame
from kyberia.pipelines.base import Source

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@SOURCES.register("video")
class VideoSource(Source):
    """Lit une vidéo frame par frame. `stride=5` garde une frame sur 5."""

    def __init__(
        self, path: str, stride: int = 1, start: int = 0, max_frames: int | None = None
    ) -> None:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.path, self.stride, self.start, self.max_frames = path, stride, start, max_frames

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(self.path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.start)
        index, emitted = self.start, 0
        try:
            while self.max_frames is None or emitted < self.max_frames:
                ok, image = cap.read()
                if not ok:
                    break
                if (index - self.start) % self.stride == 0:
                    yield Frame(
                        image=image,
                        index=index,
                        source=self.path,
                        timestamp=index / fps if fps else None,
                        meta={"fps": fps},
                    )
                    emitted += 1
                index += 1
        finally:
            cap.release()


@SOURCES.register("image_dir")
class ImageDirSource(Source):
    """Lit les images d'un dossier, triées par nom."""

    def __init__(self, path: str, recursive: bool = False) -> None:
        root = Path(path)
        if not root.is_dir():
            raise NotADirectoryError(path)
        pattern = "**/*" if recursive else "*"
        self.files = sorted(p for p in root.glob(pattern) if p.suffix.lower() in IMAGE_EXTENSIONS)

    def __iter__(self) -> Iterator[Frame]:
        for index, file in enumerate(self.files):
            image = cv2.imread(str(file))
            if image is None:
                continue
            yield Frame(image=image, index=index, source=str(file))
