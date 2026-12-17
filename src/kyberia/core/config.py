"""Chargement et validation des configs YAML.

- `_base_: chemin.yaml` (ou liste) : hérite d'une autre config puis la surcharge.
- overrides en ligne de commande : `train.epochs=10 model.params.base=yolo11s.pt`.
- variables : `vars: {video: data/raw/match.mp4}` en tête de fichier, puis `${video}`
  dans n'importe quelle valeur. Surchargées par `--var video=...` ou par le code
  (ex. `kyberia match` injecte la vidéo et le dossier de sortie du match).
"""

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


# ---------------------------------------------------------------- analyse de match


class AnalysisInputs(_Strict):
    """Clés des modèles dans le CSV de prédictions (= `key` des étapes `infer`)."""

    ball: str = "ball"
    players: str = "players"
    gestures: str = "gestures"


class AnalysisConfig(_Strict):
    """Chaîne d'analyse : prédictions brutes -> échanges, contacts, actions, stats."""

    name: str
    inputs: AnalysisInputs = Field(default_factory=AnalysisInputs)
    steps: list[ComponentConfig] = Field(default_factory=list)


CourtLandmark = Literal[
    "near_left",
    "near_right",
    "attack_near_left",
    "attack_near_right",
    "net_left",
    "net_right",
    "attack_far_left",
    "attack_far_right",
    "far_left",
    "far_right",
    "center_near",
    "center_far",
]


class CourtCalibrationConfig(_Strict):
    """Repères du terrain cliqués dans l'image, valables à partir d'un instant de la vidéo.

    Au moins 4 repères (tous ne sont pas visibles selon le cadrage). Une nouvelle
    entrée à chaque déplacement de caméra (changement de côté entre les sets).

    Deux façons de les donner :
    - `points` en pixels et `from_frame` : saisie à la main dans `match.yaml` ;
    - `normalized: true`, points en fraction (0-1) de la largeur et de la hauteur, et
      `from_seconds` : ce que produit l'app web, qui calibre dans le navigateur sans
      connaître la résolution ni les fps exacts du fichier (voir docs/web.md).
    Sans `from_frame` ni `from_seconds`, la calibration vaut dès le début.
    """

    from_frame: int | None = Field(default=None, ge=0)
    from_seconds: float | None = Field(default=None, ge=0)
    normalized: bool = False
    points: dict[CourtLandmark, tuple[float, float]]

    @model_validator(mode="after")
    def _check(self) -> "CourtCalibrationConfig":
        if self.from_frame is not None and self.from_seconds is not None:
            raise ValueError("donner `from_frame` OU `from_seconds`, pas les deux")
        if self.normalized:
            outside = [k for k, xy in self.points.items() if not all(0 <= v <= 1 for v in xy)]
            if outside:
                raise ValueError(f"points normalisés hors de [0, 1] : {outside}")
        return self

    def to_pixels(
        self, width: int, height: int, fps: float
    ) -> tuple[int, dict[str, tuple[float, float]]]:
        """(première frame, points en pixels) pour une vidéo de cette taille et de ces fps."""
        start = self.from_frame
        if start is None:
            start = round(self.from_seconds * fps) if self.from_seconds is not None else 0
        if not self.normalized:
            return start, dict(self.points)
        return start, {k: (x * width, y * height) for k, (x, y) in self.points.items()}


class MatchConfig(_Strict):
    """Description d'un match à analyser. Vit avec les données (hors git), pas dans configs/.

    `video` et `output` acceptent un chemin local ou une URI `s3://bucket/cle` (Garage).
    """

    name: str
    video: str
    output: str
    inference: str = "configs/pipelines/infer_video.yaml"
    analysis: str = "configs/analysis/default.yaml"
    fps: float | None = None  # forcer le fps si la vidéo l'annonce mal
    # Supprimer la vidéo `s3://` dès la fin de l'inférence, même en cas d'échec : posé par
    # l'app web pour les vidéos envoyées par les utilisateurs (RGPD, docs/web.md). Jamais
    # par défaut : un match de dev supprimerait une vidéo de l'espace partagé.
    delete_video_after_inference: bool = False
    court: list[CourtCalibrationConfig] = Field(default_factory=list)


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


_VAR = re.compile(r"\$\{(\w+)\}")


def interpolate(node: Any, variables: dict[str, Any]) -> Any:
    """Remplace `${nom}` dans toutes les chaînes. `"${x}"` seul garde le type de la valeur."""
    if isinstance(node, dict):
        return {k: interpolate(v, variables) for k, v in node.items()}
    if isinstance(node, list):
        return [interpolate(v, variables) for v in node]
    if not isinstance(node, str):
        return node

    def lookup(name: str) -> Any:
        if name not in variables:
            raise KeyError(f"Variable '${{{name}}}' non définie (section vars: ou --var)")
        return variables[name]

    whole = _VAR.fullmatch(node)
    if whole:
        return lookup(whole.group(1))
    return _VAR.sub(lambda m: str(lookup(m.group(1))), node)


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


def parse_assignments(items: list[str] | None) -> dict[str, Any]:
    """`["video=a.mp4", "fps=30"]` -> `{"video": "a.mp4", "fps": 30}`."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Affectation invalide '{item}', attendu nom=valeur")
        key, raw = item.split("=", 1)
        out[key] = yaml.safe_load(raw)
    return out


def load_config[C: BaseModel](
    path: str | Path,
    schema: type[C],
    overrides: list[str] | None = None,
    variables: dict[str, Any] | None = None,
) -> C:
    data = load_yaml(path)
    defaults = data.pop("vars", None) or {}
    data = interpolate(data, defaults | (variables or {}))
    data = apply_overrides(data, overrides or [])
    return schema.model_validate(data)
