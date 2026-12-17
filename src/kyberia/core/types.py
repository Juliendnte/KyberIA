"""Types de données partagés : le « contrat » entre pipelines, modèles et export.

Tout le monde parle ces types-là : un modèle renvoie des `Prediction`,
une étape de pipeline reçoit et renvoie des `Frame`.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detection:
    """Boîte englobante (YOLO & co). Coordonnées en pixels de l'image d'origine."""

    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int
    class_name: str = ""
    track_id: int | None = None  # identifiant de suivi (même objet d'une frame à l'autre)


@dataclass
class Point:
    """Point détecté (ex. position de la balle par TrackNet)."""

    x: float
    y: float
    score: float = 1.0
    label: str = ""


@dataclass
class Prediction:
    detections: list[Detection] = field(default_factory=list)
    points: list[Point] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Frame:
    """Unité qui circule dans les pipelines.

    `image` suit la convention OpenCV : HxWx3, BGR, uint8.
    `predictions` est indexé par nom de modèle pour pouvoir chaîner plusieurs modèles.
    """

    image: np.ndarray
    index: int
    source: str = ""
    timestamp: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    predictions: dict[str, Prediction] = field(default_factory=dict)
