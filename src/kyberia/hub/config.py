"""Paramètres Hugging Face, lus dans `configs/hub.yaml` (ou $KYBERIA_HUB_CONFIG).

Les noms de dépôts n'apparaissent QUE dans ce fichier : partout ailleurs on utilise
un alias (`hf://dev/...`), pour pouvoir déménager les modèles (org ynov -> org de
Lionel) en changeant une ligne.
"""

import os
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kyberia.core.config import load_config


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobConfig(_Strict):
    flavor: str = "t4-small"
    timeout: str = "30m"
    image: str = "ghcr.io/astral-sh/uv:python3.13-bookworm"
    repo_url: str
    extras: list[str] = Field(default_factory=lambda: ["torch", "yolo", "hub", "storage"])
    apt_packages: list[str] = Field(default_factory=lambda: ["libgl1", "libglib2.0-0"])
    # Variables d'environnement locales transmises au job comme secrets.
    secrets: list[str] = Field(default_factory=list)


class HubConfig(_Strict):
    org: str
    private: bool = True
    repos: dict[str, str]  # alias -> repo_id
    job: JobConfig


DEFAULT_PATH = Path("configs/hub.yaml")


@cache
def hub_config() -> HubConfig:
    path = Path(os.environ.get("KYBERIA_HUB_CONFIG", DEFAULT_PATH))
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} introuvable : lancer depuis la racine du dépôt ou définir KYBERIA_HUB_CONFIG"
        )
    return load_config(path, HubConfig)


def repo_id(alias_or_id: str) -> str:
    """`dev` -> `ynov/kyberia-models-dev` ; un identifiant complet passe tel quel."""
    if "/" in alias_or_id:
        return alias_or_id
    repos = hub_config().repos
    if alias_or_id not in repos:
        raise KeyError(f"Alias de dépôt inconnu '{alias_or_id}'. Connus : {', '.join(repos)}")
    return repos[alias_or_id]
