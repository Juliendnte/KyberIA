"""Exécuter une commande `kyberia ...` sur un GPU Hugging Face (HF Jobs, facturé à la seconde).

Le job clone CE dépôt au commit courant, installe le paquet et lance la commande : c'est
exactement le code qui tourne en local. D'où deux exigences, vérifiées avant lancement :
le dépôt n'a pas de modification non commitée, et le commit est poussé sur GitHub.

Les données ne transitent PAS par Hugging Face : la vidéo et les sorties passent par
Garage (`s3://...`), dont les identifiants sont transmis au job comme secrets. Garage doit
donc être joignable depuis Internet (voir docs/storage.md).

    kyberia job run -- match s3://kyberia-matches/m1/match.yaml
"""

import os
import shlex
import subprocess
import time

from kyberia.hub.config import hub_config
from kyberia.utils.logging import get_logger

log = get_logger(__name__)


def current_commit(require_pushed: bool = True) -> str:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise RuntimeError("Modifications non commitées : le job tournerait sur un autre code.")
    if require_pushed:
        remote = subprocess.check_output(["git", "branch", "-r", "--contains", sha], text=True)
        if not remote.strip():
            raise RuntimeError(f"Le commit {sha[:8]} n'est pas poussé : `git push` d'abord.")
    return sha


def build_command(kyberia_args: list[str], sha: str) -> str:
    job = hub_config().job
    extras = " ".join(f"--extra {e}" for e in job.extras)
    apt = " ".join(job.apt_packages)
    return " && ".join(
        [
            f"apt-get update -qq && apt-get install -y -qq {apt} > /dev/null" if apt else "true",
            f"git clone --quiet {job.repo_url} /app",
            "cd /app",
            f"git checkout --quiet {sha}",
            f"uv sync --quiet --no-dev {extras}",
            "(nvidia-smi --query-gpu=name --format=csv,noheader || echo 'pas de GPU')",
            "uv run --no-sync kyberia " + shlex.join(kyberia_args),
        ]
    )


def run_job(
    kyberia_args: list[str],
    flavor: str | None = None,
    timeout: str | None = None,
    follow: bool = True,
) -> str:
    """Lance le job, suit les logs, affiche le coût. Renvoie l'identifiant du job."""
    from huggingface_hub import HfApi

    cfg = hub_config()
    token = os.environ.get("HF_TOKEN_WRITE")
    if not token:
        raise OSError("HF_TOKEN_WRITE manquant (.env) : nécessaire pour lancer un job")
    flavor, timeout = flavor or cfg.job.flavor, timeout or cfg.job.timeout
    missing = [s for s in cfg.job.secrets if not os.environ.get(s)]
    if missing:
        raise OSError(f"Secrets à transmettre au job absents de l'environnement : {missing}")

    api = HfApi(token=token)
    sha = current_commit()
    job = api.run_job(
        image=cfg.job.image,
        command=["bash", "-c", build_command(kyberia_args, sha)],
        secrets={s: os.environ[s] for s in cfg.job.secrets},
        flavor=flavor,
        timeout=timeout,
        namespace=cfg.org,
        resource_group_id=os.environ.get("HF_RESOURCE_GROUP") or None,
    )
    log.info("Job %s (%s, max %s, commit %s) : %s", job.id, flavor, timeout, sha[:8], job.url)
    if not follow:
        return job.id

    start = time.time()
    for line in api.fetch_job_logs(job_id=job.id, namespace=cfg.org, follow=True):
        if "%|" not in line:  # barres de progression : trop verbeuses
            print(line)
    info = api.inspect_job(job_id=job.id, namespace=cfg.org)
    log.info("Statut : %s après %.1f min", info.status.stage, (time.time() - start) / 60)
    seconds = info.durations.running_secs if getattr(info, "durations", None) else None
    price = next((h.unit_cost_usd for h in api.list_jobs_hardware() if h.name == flavor), None)
    if seconds and price:
        log.info("Facturé : %ss sur %s -> ~%.3f $", seconds, flavor, seconds / 60 * price)
    return job.id
