"""Lance une expérience à partir d'une ExperimentConfig.

Chaque run est traçable : runs/<nom>/<date>/ contient la config résolue,
le commit git, et les poids produits.
"""

from pathlib import Path

import yaml

from kyberia.components import load_components
from kyberia.core.config import ExperimentConfig
from kyberia.models.base import build_model
from kyberia.utils.logging import get_logger
from kyberia.utils.runtime import create_run_dir, git_revision, seed_everything

log = get_logger(__name__)


def run_experiment(cfg: ExperimentConfig) -> Path:
    load_components()
    seed_everything(cfg.train.seed)
    run_dir = create_run_dir(cfg.output_dir, cfg.name)

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (run_dir / "git_revision.txt").write_text(git_revision() + "\n")
    log.info("Run %s -> %s", cfg.name, run_dir)

    model = build_model(cfg.model)
    best = model.train(cfg.data, cfg.train, run_dir)
    log.info("Meilleurs poids : %s", best)
    return best
