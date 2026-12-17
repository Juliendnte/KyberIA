"""TrackNet de l'ancienne équipe (Keras), réécrit en PyTorch pour réutiliser ses poids.

Architecture de `../KYBERIA/models/TrackNet/model.py`, différente de notre `TrackNet` :
U-Net à 2 niveaux, convolutions avec biais, BatchNorm epsilon 1e-3 (défaut Keras),
UNE heatmap en sortie, celle de la DERNIÈRE frame du triplet.

Prétraitement identique à l'ancien `predict.py`, sinon les poids ne valent plus rien :
image redimensionnée en 320x180, correction gamma, **BGR** (pas de conversion RVB),
valeurs dans [0, 1], triplet (t-2, t-1, t) empilé sur les canaux.
Fenêtre glissante d'une frame : les 2 premières frames n'ont pas de prédiction.

Poids : `scripts/convert_tracknet_keras.py` (.h5 -> .pt).
"""

from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from functools import cached_property
from itertools import batched
from pathlib import Path

import numpy as np

from kyberia.core.config import DataConfig, TrainConfig
from kyberia.core.registry import MODELS
from kyberia.core.types import Frame, Prediction
from kyberia.models.base import VisionModel
from kyberia.models.tracknet.model import heatmap_to_point

SEQ_LEN = 3
# (entrée, sortie) des 10 convolutions 3x3, dans l'ordre Keras conv2d ... conv2d_9.
CONV_CHANNELS = [
    (9, 64), (64, 64),                # encodeur 1 (skip1)
    (64, 128), (128, 128),            # encodeur 2 (skip2)
    (128, 256), (256, 256),           # goulot
    (256 + 128, 128), (128, 128),     # décodeur 2
    (128 + 64, 64), (64, 64),         # décodeur 1
]  # fmt: skip
KERAS_BN_EPS = 1e-3


def build_network():
    """Réseau PyTorch (construit à la demande : torch reste une dépendance optionnelle)."""
    import torch
    from torch import nn

    def block(i: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        for c_in, c_out in CONV_CHANNELS[i : i + 2]:
            layers += [
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out, eps=KERAS_BN_EPS),
                nn.ReLU(inplace=True),
            ]
        return nn.Sequential(*layers)

    class TrackNetKeras(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1, self.enc2, self.mid = block(0), block(2), block(4)
            self.dec2, self.dec1 = block(6), block(8)
            self.head = nn.Conv2d(64, 1, 1)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """(B, 9, H, W) -> (B, H, W). H et W divisibles par 4."""
            s1 = self.enc1(x)
            s2 = self.enc2(self.pool(s1))
            m = self.mid(self.pool(s2))
            d2 = self.dec2(torch.cat([self.up(m), s2], dim=1))
            d1 = self.dec1(torch.cat([self.up(d2), s1], dim=1))
            return torch.sigmoid(self.head(d1))[:, 0]

    return TrackNetKeras()


def state_dict_from_keras(
    convs: Sequence[tuple[np.ndarray, np.ndarray]],
    bns: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    """Poids Keras -> state_dict de `build_network()`.

    convs : 11 couples (kernel HxWxInxOut, bias), dans l'ordre du réseau (la dernière = sortie).
    bns   : 10 quadruplets (gamma, beta, moving_mean, moving_variance), dans l'ordre.
    """
    import torch

    if len(convs) != 11 or len(bns) != 10:
        raise ValueError(f"attendu 11 convolutions et 10 BatchNorm, reçu {len(convs)} / {len(bns)}")
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))  # noqa: E731
    modules = ["enc1", "enc1", "enc2", "enc2", "mid", "mid", "dec2", "dec2", "dec1", "dec1"]
    state = {}
    for i, (name, (kernel, bias), (gamma, beta, mean, var)) in enumerate(
        zip(modules, convs[:10], bns, strict=True)
    ):
        conv, bn = f"{name}.{(i % 2) * 3}", f"{name}.{(i % 2) * 3 + 1}"
        if kernel.shape[2:] != CONV_CHANNELS[i]:
            raise ValueError(f"convolution {i} : {kernel.shape} au lieu de {CONV_CHANNELS[i]}")
        state[f"{conv}.weight"] = t(kernel.transpose(3, 2, 0, 1))
        state[f"{conv}.bias"] = t(bias)
        state[f"{bn}.weight"], state[f"{bn}.bias"] = t(gamma), t(beta)
        state[f"{bn}.running_mean"], state[f"{bn}.running_var"] = t(mean), t(var)
        state[f"{bn}.num_batches_tracked"] = torch.tensor(0)
    kernel, bias = convs[10]
    state["head.weight"], state["head.bias"] = t(kernel.transpose(3, 2, 0, 1)), t(bias)
    return state


def gamma_lut(gamma: float) -> np.ndarray:
    """Même table que l'ancien `build_gamma_lut` : gamma > 1 éclaircit les zones sombres."""
    return np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype("uint8")


@MODELS.register("tracknet_keras")
class TrackNetKerasModel(VisionModel):
    """Inférence seule avec les poids hérités. Pour entraîner : modèle `tracknet`."""

    def __init__(
        self,
        weights: str | None = None,
        input_size: tuple[int, int] = (180, 320),  # (H, W) de l'entraînement Keras
        gamma: float = 1.2,
        threshold: float = 0.5,
        batch_size: int = 32,
        device: str = "auto",
    ) -> None:
        super().__init__(weights)
        self.input_size, self.gamma, self.threshold = tuple(input_size), gamma, threshold
        self.batch_size, self.device_name = batch_size, device
        self._lut = gamma_lut(gamma)

    @cached_property
    def device(self) -> str:
        from kyberia.utils.runtime import resolve_device

        return resolve_device(self.device_name)

    @cached_property
    def net(self):
        try:
            import torch
        except ImportError as e:
            raise ImportError("torch manquant : `uv sync --extra torch`") from e
        if not self.weights:
            raise ValueError("tracknet_keras sans poids : convertir le .h5 d'abord")
        net = build_network()
        net.load_state_dict(torch.load(self.weights, map_location="cpu"))
        return net.to(self.device).eval()

    def train(self, data: DataConfig, train: TrainConfig, run_dir: Path) -> Path:
        raise NotImplementedError("tracknet_keras sert à l'inférence ; entraîner `tracknet`")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """BGR uint8 HxWx3 -> 3xhxw float32, comme l'ancien predict.py."""
        import cv2

        h, w = self.input_size
        small = cv2.LUT(cv2.resize(image, (w, h)), self._lut)
        return small.transpose(2, 0, 1).astype(np.float32) / 255.0

    def _run(self, triplets: list[np.ndarray]) -> np.ndarray:
        import torch

        x = torch.from_numpy(np.stack(triplets)).to(self.device)
        with torch.inference_mode():
            return self.net(x).float().cpu().numpy()

    def predict(self, frames: Sequence[Frame]) -> list[Prediction]:
        return [p for _, p in self.predict_stream(frames, self.batch_size)]

    def predict_stream(
        self, frames: Iterable[Frame], batch_size: int = 32
    ) -> Iterator[tuple[Frame, Prediction]]:
        history: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
        for batch in batched(frames, batch_size, strict=False):
            triplets, targets = [], []
            for frame in batch:
                history.append(self.preprocess(frame.image))
                if len(history) == SEQ_LEN:
                    triplets.append(np.concatenate(history, axis=0))
                    targets.append(frame)
            heatmaps = iter(self._run(triplets)) if triplets else iter(())
            for frame in batch:
                if targets and frame is targets[0]:
                    targets.pop(0)
                    h, w = frame.image.shape[:2]
                    point = heatmap_to_point(next(heatmaps), self.threshold, (w, h))
                    yield frame, Prediction(points=[point] if point else [])
                else:
                    yield frame, Prediction()
