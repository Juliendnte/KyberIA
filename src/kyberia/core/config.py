"""Chargement et validation des configs YAML.

- `_base_: chemin.yaml` (ou liste) : hérite d'une autre config puis la surcharge.
- overrides en ligne de commande : `train.epochs=10 model.params.base=yolo11s.pt`.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------- schémas


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ComponentConfig(_Strict):
    """Référence à un composant enregistré + ses paramètres."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(ComponentConfig):
    weights: str | None = None


class DataConfig(_Strict):
    path: str
    params: dict[str, Any] = Field(default_factory=dict)


class TrainConfig(_Strict):
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1e-3
    device: str = "auto"  # auto | cpu | cuda | cuda:0 | mps
    seed: int = 42
    num_workers: int = 4
    extra: dict[str, Any] = Field(default_factory=dict)  # options propres au modèle


class ExperimentConfig(_Strict):
    name: str
    model: ModelConfig
    data: DataConfig
    train: TrainConfig = Field(default_factory=TrainConfig)
    output_dir: str = "runs"


class PipelineConfig(_Strict):
    name: str
    source: ComponentConfig
    steps: list[ComponentConfig] = Field(default_factory=list)


# ---------------------------------------------------------------- chargement


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    bases = data.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict[str, Any] = {}
    for base in bases:
        merged = deep_merge(merged, load_yaml(path.parent / base))
    return deep_merge(merged, data)


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override invalide '{item}', attendu cle.sous_cle=valeur")
        dotted, raw = item.split("=", 1)
        node = data
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = yaml.safe_load(raw)
    return data


def load_config[C: BaseModel](
    path: str | Path, schema: type[C], overrides: list[str] | None = None
) -> C:
    data = apply_overrides(load_yaml(path), overrides or [])
    return schema.model_validate(data)
