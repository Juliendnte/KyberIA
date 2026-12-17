"""Analyse complète d'un match : vidéo -> prédictions -> analyse -> stats par poste.

    kyberia match data/matches/m1/match.yaml                 # tout en local
    kyberia match s3://kyberia-matches/m1/match.yaml         # entrées/sorties sur Garage
    kyberia match ... --skip-inference                        # réanalyser sans refaire l'inférence

Sorties (dans `output` du match) :
    predictions.csv, predictions.meta.json   sorties brutes des modèles
    analysis/ball.csv, players.csv, ...      tableaux d'analyse (voir analysis/match.py)
    analysis/actions.csv                     à corriger à la main si besoin, puis
                                             `kyberia restats <output>/analysis`
"""

from pathlib import Path

from kyberia import storage
from kyberia.analysis.base import AnalysisPipeline
from kyberia.analysis.court import CourtCalibrations
from kyberia.analysis.match import MatchData, VideoInfo, load_match
from kyberia.analysis.stats import Stats
from kyberia.components import load_components
from kyberia.core.config import AnalysisConfig, MatchConfig, PipelineConfig, load_config
from kyberia.pipelines.base import Pipeline
from kyberia.utils.logging import get_logger

log = get_logger(__name__)


def local_output_dir(cfg: MatchConfig) -> Path:
    if storage.is_remote(cfg.output):
        bucket, key = storage.split_uri(cfg.output)
        return storage.CACHE_DIR / "outputs" / bucket / key
    return Path(cfg.output)


def run_inference(cfg: MatchConfig, out: Path) -> None:
    """Vidéo -> predictions.csv. En prod, la copie locale n'existe que pendant ce bloc
    (storage.local_copy) et, si le match le demande, la vidéo source est supprimée à la fin,
    même si l'inférence plante."""
    try:
        with storage.local_copy(cfg.video) as video:
            pipe_cfg = load_config(
                cfg.inference,
                PipelineConfig,
                variables={"video": str(video), "output_dir": str(out)},
            )
            Pipeline.from_config(pipe_cfg).run()
    finally:
        if cfg.delete_video_after_inference:
            if storage.is_remote(cfg.video):
                storage.delete(cfg.video)
            else:
                log.warning("Vidéo locale %s non supprimée : pas un objet s3://", cfg.video)


def run_match(
    match_uri: str, overrides: list[str] | None = None, skip_inference: bool = False
) -> Path:
    load_components()
    cfg = load_config(storage.fetch(match_uri), MatchConfig, overrides)
    out = local_output_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions.csv"

    if skip_inference:
        if not predictions.is_file():
            raise FileNotFoundError(f"{predictions} absent : relancer sans --skip-inference")
    else:
        run_inference(cfg, out)

    analysis_cfg = load_config(cfg.analysis, AnalysisConfig)
    video_info = VideoInfo.read(predictions, cfg.fps)
    court = CourtCalibrations.from_config(
        cfg.court, (video_info.width, video_info.height), video_info.fps
    )
    match = load_match(predictions, analysis_cfg.inputs, court, fps=cfg.fps)
    AnalysisPipeline.from_config(analysis_cfg).run(match)
    analysis_dir = match.save(out / "analysis")
    log.info("Analyse écrite dans %s", analysis_dir)

    if storage.is_remote(cfg.output):
        storage.push(out, cfg.output)
    return analysis_dir


def restats(analysis_dir: str | Path, filmed_team_only: bool = True) -> Path:
    """Recalcule stats.csv / summary.csv après correction manuelle de actions.csv."""
    match = MatchData.load(analysis_dir)
    Stats(filmed_team_only).run(match)
    return match.save(analysis_dir)
