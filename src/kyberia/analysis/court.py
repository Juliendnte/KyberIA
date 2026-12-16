"""Géométrie du terrain : passage image -> terrain (homographie) et zones 1 à 6.

Repère terrain (mètres), vu depuis la caméra placée DERRIÈRE l'équipe filmée :

    y = 18  ┌─────────────────┐  ligne de fond adverse      (far_left / far_right)
            │   côté adverse  │
    y = 12  ├ ─ ─ ─ ─ ─ ─ ─ ─ ┤  ligne des 3 m adverse
    y = 9   ╞═════ filet ═════╡                              (net_left / net_right)
    y = 6   ├ ─ ─ ─ ─ ─ ─ ─ ─ ┤  ligne des 3 m (attack_near_*)
            │  équipe filmée  │
    y = 0   └─────────────────┘  ligne de fond côté caméra   (near_left / near_right)
          x = 0             x = 9
     (gauche de l'image)   (droite de l'image)

Zones de l'équipe filmée (elle regarde le filet, sa gauche = gauche de l'image) :

    filet
    4 | 3 | 2      avant  : 6 <= y <= 9
    5 | 6 | 1      arrière: y < 6
    caméra

Côté adverse, l'équipe regarde la caméra : zones en miroir (sa zone 4 est à droite de l'image).

La projection n'est valable que pour des points AU SOL (pieds des joueurs). Le ballon est
en l'air : sa position image ne se projette pas sur le terrain, on utilise le joueur au contact.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from kyberia.core.config import CourtCalibrationConfig

COURT_WIDTH, COURT_LENGTH, NET_Y, ATTACK_LINE_DIST = 9.0, 18.0, 9.0, 3.0

LANDMARKS: dict[str, tuple[float, float]] = {
    "near_left": (0.0, 0.0),
    "near_right": (9.0, 0.0),
    "center_near": (4.5, 0.0),
    "attack_near_left": (0.0, 6.0),
    "attack_near_right": (9.0, 6.0),
    "net_left": (0.0, 9.0),
    "net_right": (9.0, 9.0),
    "attack_far_left": (0.0, 12.0),
    "attack_far_right": (9.0, 12.0),
    "far_left": (0.0, 18.0),
    "far_right": (9.0, 18.0),
    "center_far": (4.5, 18.0),
}

NEAR, FAR = "near", "far"  # near = équipe filmée


@dataclass
class CourtCalibration:
    """Homographie image -> terrain, valable à partir de `from_frame`."""

    homography: np.ndarray
    from_frame: int = 0

    @classmethod
    def from_landmarks(
        cls, points: dict[str, tuple[float, float]], from_frame: int = 0
    ) -> "CourtCalibration":
        if len(points) < 4:
            raise ValueError(f"Il faut au moins 4 repères du terrain, reçu {len(points)}")
        unknown = set(points) - set(LANDMARKS)
        if unknown:
            raise ValueError(f"Repères inconnus : {sorted(unknown)}. Connus : {sorted(LANDMARKS)}")
        image = np.array([points[k] for k in points], dtype=np.float64)
        court = np.array([LANDMARKS[k] for k in points], dtype=np.float64)
        h, _ = cv2.findHomography(image, court, method=0)
        if h is None:
            raise ValueError("Homographie impossible : repères alignés ou dupliqués ?")
        return cls(homography=h, from_frame=from_frame)

    def image_to_court(self, xy: np.ndarray) -> np.ndarray:
        """(N, 2) pixels -> (N, 2) mètres."""
        pts = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.empty((0, 2))
        return cv2.perspectiveTransform(pts, self.homography).reshape(-1, 2)


@dataclass
class CourtCalibrations:
    """Une calibration par position de caméra (elle bouge quand les équipes changent de côté)."""

    items: list[CourtCalibration] = field(default_factory=list)

    @classmethod
    def from_config(
        cls,
        configs: list[CourtCalibrationConfig],
        size: tuple[int, int] | None = None,
        fps: float | None = None,
    ) -> "CourtCalibrations":
        """`size` (largeur, hauteur) et `fps` : requis pour les points normalisés et
        `from_seconds` (calibrations venues de l'app web)."""
        items = []
        for c in configs:
            needs_video = c.normalized or c.from_seconds is not None
            if needs_video and (size is None or not fps):
                raise ValueError(
                    "calibration normalisée ou en secondes : taille et fps de la vidéo requis"
                )
            width, height = size or (0, 0)
            start, points = c.to_pixels(width, height, fps or 0.0)
            items.append(CourtCalibration.from_landmarks(points, start))
        return cls(sorted(items, key=lambda c: c.from_frame))

    def __bool__(self) -> bool:
        return bool(self.items)

    def project(self, frames: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Projette chaque point avec la calibration en vigueur à sa frame. NaN avant la 1re."""
        frames = np.asarray(frames)
        out = np.full((len(frames), 2), np.nan)
        starts = [c.from_frame for c in self.items] + [np.inf]
        for calib, start, end in zip(self.items, starts[:-1], starts[1:], strict=True):
            mask = (frames >= start) & (frames < end)
            if mask.any():
                out[mask] = calib.image_to_court(np.asarray(xy)[mask])
        return out


def zone_of(court_x: np.ndarray, court_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Côté (`near`/`far`) et zone (1-6) de points terrain. Les points hors terrain sont
    rattachés à la zone la plus proche (le serveur est derrière la ligne de fond)."""
    raw_x, y = np.asarray(court_x, dtype=float), np.asarray(court_y, dtype=float)
    invalid = np.isnan(raw_x) | np.isnan(y)
    x = np.clip(np.where(invalid, 0.0, raw_x), 0, COURT_WIDTH - 1e-9)
    third = (x // (COURT_WIDTH / 3)).astype(int)  # 0 gauche, 1 milieu, 2 droite (image)

    near = y <= NET_Y
    front = np.where(near, y >= NET_Y - ATTACK_LINE_DIST, y <= NET_Y + ATTACK_LINE_DIST)
    # Tables [gauche, milieu, droite] vues de la caméra.
    near_front, near_back = np.array([4, 3, 2]), np.array([5, 6, 1])
    far_front, far_back = np.array([2, 3, 4]), np.array([1, 6, 5])
    zone = np.where(
        near,
        np.where(front, near_front[third], near_back[third]),
        np.where(front, far_front[third], far_back[third]),
    )
    side = np.where(near, NEAR, FAR)
    return np.where(invalid, "", side), np.where(invalid, 0, zone)
