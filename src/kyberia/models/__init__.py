"""Modèles disponibles. Chaque sous-package enregistre son modèle dans MODELS."""

from kyberia.models import tracknet, yolo  # noqa: F401
from kyberia.models.base import VisionModel, build_model

__all__ = ["VisionModel", "build_model"]
