"""Point d'entrée : `uv run kyberia --help`."""

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from kyberia.components import load_components
from kyberia.core.config import (
    AnalysisConfig,
    ExperimentConfig,
    PipelineConfig,
    load_config,
    parse_assignments,
)
from kyberia.core.registry import ANALYZERS, MODELS, SOURCES, STEPS

load_dotenv()  # .env à la racine : tokens HF, accès Garage (voir .env.example)

app = typer.Typer(
    help="KyberIA : analyse vidéo de matchs de volley (modèles, pipelines, stats par poste).",
    no_args_is_help=True,
)
hub_app = typer.Typer(help="Poids des modèles sur Hugging Face.", no_args_is_help=True)
job_app = typer.Typer(help="Calcul GPU sur Hugging Face Jobs.", no_args_is_help=True)
storage_app = typer.Typer(help="Fichiers sur Garage (s3://...).", no_args_is_help=True)
app.add_typer(hub_app, name="hub")
app.add_typer(job_app, name="job")
app.add_typer(storage_app, name="storage")

Overrides = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Surcharge de config, ex. -s train.epochs=5"),
]
Variables = Annotated[
    list[str] | None,
    typer.Option("--var", "-v", help="Variable ${nom} de la config, ex. -v video=data/raw/m1.mp4"),
]


# ---------------------------------------------------------------- modèles et pipelines


@app.command()
def train(config: Path, overrides: Overrides = None) -> None:
    """Entraîne / fine-tune un modèle à partir d'une config d'expérience."""
    from kyberia.training.runner import run_experiment

    run_experiment(load_config(config, ExperimentConfig, overrides))


@app.command()
def pipeline(config: Path, overrides: Overrides = None, variables: Variables = None) -> None:
    """Exécute un pipeline de frames (prétraitement ou inférence)."""
    from kyberia.pipelines.base import Pipeline

    load_components()
    cfg = load_config(config, PipelineConfig, overrides, parse_assignments(variables))
    Pipeline.from_config(cfg).run()


@app.command("list")
def list_components() -> None:
    """Liste les composants enregistrés (utilisables dans les configs)."""
    load_components()
    for title, registry in (
        ("Modèles", MODELS),
        ("Sources", SOURCES),
        ("Étapes", STEPS),
        ("Analyse", ANALYZERS),
    ):
        typer.echo(f"{title}: {', '.join(registry.names())}")


# ---------------------------------------------------------------- analyse de match


@app.command()
def match(
    match_file: Annotated[str, typer.Argument(help="match.yaml local ou s3://...")],
    overrides: Overrides = None,
    skip_inference: Annotated[
        bool, typer.Option(help="Réutiliser predictions.csv déjà présent")
    ] = False,
) -> None:
    """Analyse complète d'un match : inférence, analyse, stats par poste."""
    from kyberia.workflows.match import run_match

    out = run_match(match_file, overrides, skip_inference)
    typer.echo(f"Résultats : {out}")


@app.command()
def analyze(
    predictions: Path,
    output: Path,
    config: Annotated[Path, typer.Option()] = Path("configs/analysis/default.yaml"),
    overrides: Overrides = None,
) -> None:
    """Analyse seule, sur un predictions.csv existant (sans calibration du terrain)."""
    from kyberia.analysis import AnalysisPipeline, load_match

    load_components()
    cfg = load_config(config, AnalysisConfig, overrides)
    m = load_match(predictions, cfg.inputs)
    AnalysisPipeline.from_config(cfg).run(m)
    typer.echo(f"Résultats : {m.save(output)}")


@app.command()
def restats(analysis_dir: Path) -> None:
    """Recalcule les stats après correction manuelle de actions.csv."""
    from kyberia.workflows.match import restats as run

    typer.echo(f"Stats recalculées : {run(analysis_dir)}")


@app.command()
def datavolley(
    dvw: Path,
    output: Path,
    fps: Annotated[float, typer.Option(help="fps de la vidéo, pour la colonne frame")] = 30.0,
) -> None:
    """Fichier DataVolley (.dvw) -> actions.csv, points.csv, players.csv (référence FFVB)."""
    from kyberia.evaluation.datavolley import read_dvw, video_name

    m = read_dvw(dvw)
    output.mkdir(parents=True, exist_ok=True)
    m.with_frames(fps).to_csv(output / "actions.csv", index=False)
    m.points.to_csv(output / "points.csv", index=False)
    m.players.to_csv(output / "players.csv", index=False)
    typer.echo(
        f"{m.home} - {m.away} (vidéo : {video_name(m)}) : {len(m.actions)} touches, "
        f"{len(m.points)} points -> {output}"
    )


@app.command("eval-rallies")
def eval_rallies(
    analysis_dir: Annotated[Path, typer.Argument(help="Sortie de `kyberia analyze` (rallies.csv)")],
    dvw: Annotated[Path, typer.Argument(help="Fichier DataVolley du même match")],
    end_margin_s: Annotated[
        float, typer.Option(help="Dernière touche -> ballon mort (DataVolley n'a pas la fin)")
    ] = 2.0,
    boundary_s: Annotated[
        float, typer.Option(help="Marge ignorée autour des frontières (DataVolley est à 1 s)")
    ] = 1.0,
) -> None:
    """Compare le découpage JEU / NON_JEU aux échanges DataVolley (référence FFVB)."""
    import json

    import pandas as pd

    from kyberia.evaluation.datavolley import read_dvw
    from kyberia.evaluation.rallies import rally_scores, reference_rallies

    video = json.loads((analysis_dir / "video.json").read_text())
    ref = reference_rallies(read_dvw(dvw).actions, end_margin_s)
    pred = pd.read_csv(analysis_dir / "rallies.csv")
    scores = rally_scores(pred, ref, video["n_frames"], video["fps"], boundary_s)
    typer.echo(json.dumps(scores, indent=2))


# ---------------------------------------------------------------- Hugging Face


@hub_app.command("push-run")
def hub_push_run(
    run_dir: Path,
    repo: Annotated[str, typer.Option(help="Alias (configs/hub.yaml) ou repo_id")] = "dev",
    tag: Annotated[str | None, typer.Option(help="Tag de version, ex. v1.0")] = None,
) -> None:
    """Publie un run d'entraînement (poids, config, commit, métriques)."""
    from kyberia.hub.push import push_run

    typer.echo(push_run(run_dir, repo, tag))


@hub_app.command("push-file")
def hub_push_file(local: Path, path_in_repo: str, repo: str = "dev") -> None:
    """Publie un fichier de poids isolé (ex. hérité de l'ancienne équipe)."""
    from kyberia.hub.push import push_file

    typer.echo(push_file(local, path_in_repo, repo))


@hub_app.command("pull")
def hub_pull(ref: Annotated[str, typer.Argument(help="hf://alias/chemin[@révision]")]) -> None:
    """Télécharge des poids dans le cache et affiche leur chemin local."""
    from kyberia.hub.weights import resolve_weights

    typer.echo(resolve_weights(ref))


@job_app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def job_run(
    ctx: typer.Context,
    flavor: Annotated[str | None, typer.Option(help="Défaut : configs/hub.yaml")] = None,
    timeout: Annotated[str | None, typer.Option(help="Plafond de coût, ex. 90m")] = None,
    follow: bool = True,
) -> None:
    """Lance `kyberia <args>` sur GPU : kyberia job run -- match s3://.../match.yaml"""
    from kyberia.hub.jobs import run_job

    if not ctx.args:
        raise typer.BadParameter("Commande à lancer manquante, ex. -- match s3://.../match.yaml")
    run_job(ctx.args, flavor, timeout, follow)


# ---------------------------------------------------------------- Garage


@storage_app.command("get")
def storage_get(uri: str) -> None:
    """Télécharge s3://bucket/cle dans le cache local."""
    from kyberia.storage import fetch

    typer.echo(fetch(uri))


@storage_app.command("put")
def storage_put(local: Path, uri: str) -> None:
    """Envoie un fichier ou un dossier vers s3://bucket/prefixe."""
    from kyberia.storage import push

    push(local, uri)


@storage_app.command("ls")
def storage_ls(uri: str) -> None:
    """Liste les clés sous s3://bucket/prefixe."""
    from kyberia.storage import list_keys

    for key in list_keys(uri):
        typer.echo(key)


if __name__ == "__main__":
    app()
