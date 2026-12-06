"""Point d'entrée : `uv run kyberia --help`."""

from pathlib import Path
from typing import Annotated

import typer

from kyberia.components import load_components
from kyberia.core.config import ExperimentConfig, PipelineConfig, load_config
from kyberia.core.registry import MODELS, SOURCES, STEPS

app = typer.Typer(
    help="KyberIA : fine-tuning vision & pipelines de prétraitement.", no_args_is_help=True
)

Overrides = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Surcharge de config, ex. -s train.epochs=5"),
]


@app.command()
def train(config: Path, overrides: Overrides = None) -> None:
    """Entraîne / fine-tune un modèle à partir d'une config d'expérience."""
    from kyberia.training.runner import run_experiment

    run_experiment(load_config(config, ExperimentConfig, overrides))


@app.command()
def pipeline(config: Path, overrides: Overrides = None) -> None:
    """Exécute un pipeline (prétraitement ou inférence)."""
    from kyberia.pipelines.base import Pipeline

    load_components()
    Pipeline.from_config(load_config(config, PipelineConfig, overrides)).run()


@app.command("list")
def list_components() -> None:
    """Liste les composants enregistrés (utilisables dans les configs)."""
    load_components()
    for title, registry in (("Modèles", MODELS), ("Sources", SOURCES), ("Étapes", STEPS)):
        typer.echo(f"{title}: {', '.join(registry.names())}")


if __name__ == "__main__":
    app()
