"""Dataset TrackNet.

Format attendu (produit par nos pipelines de prétraitement) :

    <split>/                      ex. data/processed/ball/train/
        <clip>/
            labels.csv            colonnes : frame,visible,x,y
            000000.jpg ...        (frame = nom du fichier image)

x, y sont en pixels de l'image d'origine ; visible vaut 0 ou 1.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def to_input_tensor(images: list[np.ndarray], size_hw: tuple[int, int]) -> torch.Tensor:
    """Liste de N images BGR -> tenseur (3*N, H, W) normalisé dans [0, 1]."""
    h, w = size_hw
    chans = [
        cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        for img in images
    ]
    return torch.from_numpy(np.concatenate(chans, axis=0).astype(np.float32) / 255.0)


def gaussian_heatmap(size_hw: tuple[int, int], x: float, y: float, sigma: float) -> np.ndarray:
    h, w = size_hw
    xs, ys = np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)[:, None]
    return np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma**2))


class TrackNetDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        seq_len: int = 3,
        input_size: tuple[int, int] = (288, 512),
        sigma: float = 2.5,
    ) -> None:
        self.seq_len, self.input_size, self.sigma = seq_len, tuple(input_size), sigma
        self.samples: list[tuple[Path, list[dict]]] = []
        for clip in sorted(p for p in Path(root).iterdir() if (p / "labels.csv").is_file()):
            rows = pd.read_csv(clip / "labels.csv").sort_values("frame").to_dict("records")
            for i in range(len(rows) - seq_len + 1):
                self.samples.append((clip, rows[i : i + seq_len]))
        if not self.samples:
            raise ValueError(f"Aucune séquence trouvée dans {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        clip, rows = self.samples[idx]
        images = [cv2.imread(str(clip / str(r["frame"]))) for r in rows]
        orig_h, orig_w = images[0].shape[:2]
        h, w = self.input_size
        heatmaps = np.zeros((self.seq_len, h, w), dtype=np.float32)
        for i, r in enumerate(rows):
            if int(r["visible"]):
                heatmaps[i] = gaussian_heatmap(
                    (h, w), r["x"] * w / orig_w, r["y"] * h / orig_h, self.sigma
                )
        return to_input_tensor(images, (h, w)), torch.from_numpy(heatmaps)
