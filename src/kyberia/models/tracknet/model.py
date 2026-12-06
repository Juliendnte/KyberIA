"""Wrapper TrackNet : suivi de petits objets rapides (balle) par heatmap.

torch est importé paresseusement : ce module reste importable sans l'extra `torch`.
"""

from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property
from itertools import batched
from pathlib import Path

import numpy as np

from kyberia.core.config import DataConfig, TrainConfig
from kyberia.core.registry import MODELS
from kyberia.core.types import Frame, Point, Prediction
from kyberia.models.base import VisionModel


def heatmap_to_point(
    heatmap: np.ndarray, threshold: float, orig_wh: tuple[int, int]
) -> Point | None:
    peak = float(heatmap.max())
    if peak < threshold:
        return None
    y, x = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
    h, w = heatmap.shape
    return Point(x=x * orig_wh[0] / w, y=y * orig_wh[1] / h, score=peak, label="ball")


@MODELS.register("tracknet")
class TrackNetModel(VisionModel):
    def __init__(
        self,
        weights: str | None = None,
        seq_len: int = 3,
        input_size: tuple[int, int] = (288, 512),  # (H, W)
        sigma: float = 2.5,
        threshold: float = 0.5,
        device: str = "auto",
    ) -> None:
        super().__init__(weights)
        self.seq_len, self.input_size = seq_len, tuple(input_size)
        self.sigma, self.threshold, self.device_name = sigma, threshold, device

    @cached_property
    def device(self) -> str:
        from kyberia.utils.runtime import resolve_device

        return resolve_device(self.device_name)

    @cached_property
    def net(self):
        try:
            import torch

            from kyberia.models.tracknet.network import TrackNet
        except ImportError as e:
            raise ImportError("torch manquant : `uv sync --extra torch`") from e
        net = TrackNet(in_frames=self.seq_len, out_frames=self.seq_len)
        if self.weights:
            net.load_state_dict(torch.load(self.weights, map_location="cpu"))
        return net.to(self.device)

    # ------------------------------------------------------------ entraînement

    def train(self, data: DataConfig, train: TrainConfig, run_dir: Path) -> Path:
        from kyberia.models.tracknet.dataset import TrackNetDataset
        from kyberia.models.tracknet.network import weighted_bce
        from kyberia.training.torch_trainer import TorchTrainer

        def make(split: str) -> TrackNetDataset | None:
            path = Path(data.path) / split
            if not path.is_dir():
                return None
            return TrackNetDataset(path, self.seq_len, self.input_size, self.sigma)

        train_ds = make("train")
        if train_ds is None:
            raise FileNotFoundError(f"{data.path}/train introuvable")
        trainer = TorchTrainer(self.net, weighted_bce, train, run_dir)
        return trainer.fit(train_ds, make("val"))

    # ------------------------------------------------------------ inférence

    def predict(self, frames: Sequence[Frame]) -> list[Prediction]:
        import torch

        from kyberia.models.tracknet.dataset import to_input_tensor

        self.net.eval()
        predictions: list[Prediction] = []
        for window in batched(frames, self.seq_len, strict=False):
            n = len(window)
            images = [f.image for f in window]
            images += [images[-1]] * (self.seq_len - n)  # padding de la dernière fenêtre
            x = to_input_tensor(images, self.input_size).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                heatmaps = self.net(x)[0].cpu().numpy()
            for frame, hm in zip(window, heatmaps[:n], strict=True):
                h, w = frame.image.shape[:2]
                point = heatmap_to_point(hm, self.threshold, (w, h))
                predictions.append(Prediction(points=[point] if point else []))
        return predictions

    def predict_stream(
        self, frames: Iterable[Frame], batch_size: int = 8
    ) -> Iterator[tuple[Frame, Prediction]]:
        # Garder des fenêtres alignées sur seq_len même entre deux batchs.
        size = max(1, batch_size // self.seq_len) * self.seq_len
        yield from super().predict_stream(frames, size)
