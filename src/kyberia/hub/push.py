"""Publication de poids sur le Hub (gratuit : héberger ne consomme pas de crédits).

Un run d'entraînement part tel quel sous `<expérience>/<date>/` dans le dépôt :
poids, config résolue, commit git, métriques. On sait toujours d'où vient un poids.
Pour la production : publier dans `prod` puis poser un tag (`--tag v1.0`).

Token : HF_TOKEN_WRITE (écriture). Resource group : HF_RESOURCE_GROUP (facturation).
"""

import os
from pathlib import Path

from kyberia.hub.config import hub_config, repo_id
from kyberia.utils.logging import get_logger

log = get_logger(__name__)

# Fichiers d'un run à publier (les checkpoints intermédiaires restent en local).
RUN_FILES = (
    "config.yaml",
    "git_revision.txt",
    "metrics.csv",
    "dataset.yaml",
    "weights/best.pt",
    "yolo/weights/best.pt",
    "yolo/results.csv",
    "yolo/args.yaml",
)


def _api():
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise ImportError("huggingface_hub manquant : `uv sync --extra hub`") from e
    token = os.environ.get("HF_TOKEN_WRITE")
    if not token:
        raise OSError("HF_TOKEN_WRITE manquant (.env) : token avec droit d'écriture")
    return HfApi(token=token)


def ensure_repo(api, repo: str) -> None:
    api.create_repo(
        repo,
        private=hub_config().private,
        exist_ok=True,
        resource_group_id=os.environ.get("HF_RESOURCE_GROUP") or None,
    )


def push_run(run_dir: str | Path, repo: str = "dev", tag: str | None = None) -> str:
    """Publie un dossier `runs/<expérience>/<date>` (suit le lien `latest`). Renvoie l'URL."""
    run = Path(run_dir).resolve()
    files = [run / f for f in RUN_FILES if (run / f).is_file()]
    if not any(f.suffix == ".pt" for f in files):
        raise FileNotFoundError(f"Aucun best.pt dans {run} : entraînement terminé ?")
    api, rid = _api(), repo_id(repo)
    ensure_repo(api, rid)
    prefix = f"{run.parent.name}/{run.name}"
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(f"{prefix}/{f.relative_to(run).as_posix()}", str(f)) for f in files]
    info = api.create_commit(rid, operations=ops, commit_message=f"Run {prefix}")
    log.info("Publié : %s (%d fichiers)", info.commit_url, len(files))
    if tag:
        api.create_tag(rid, tag=tag, revision=info.oid)
        log.info("Tag %s -> hf://%s/%s/...@%s", tag, repo, prefix, tag)
    return info.commit_url


def push_file(local: str | Path, path_in_repo: str, repo: str = "dev") -> str:
    """Publie un fichier isolé (ex. poids hérités de l'ancienne équipe)."""
    api, rid = _api(), repo_id(repo)
    ensure_repo(api, rid)
    return api.upload_file(
        path_or_fileobj=str(local),
        path_in_repo=path_in_repo,
        repo_id=rid,
        commit_message=f"Ajoute {path_in_repo}",
    )
