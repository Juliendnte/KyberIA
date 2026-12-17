"""Poids de modèles hébergés sur le Hub.

Référence dans une config : `hf://<alias>/<chemin>[@<révision>]`
    hf://dev/yolo/best_lionel.pt              dernière version du dépôt dev
    hf://prod/tracknet/best.pt@v1.0           figé sur un tag (à utiliser en production)
    hf://ynov/kyberia-models-dev/yolo/x.pt    identifiant complet (si pas d'alias)

Le téléchargement est gratuit et mis en cache (~/.cache/huggingface).
Token lu dans HF_TOKEN (lecture seule suffit).
"""

from pathlib import PurePosixPath

PREFIX = "hf://"


def parse_ref(ref: str) -> tuple[str, str, str | None]:
    """`hf://dev/yolo/x.pt@v1` -> (repo_id, `yolo/x.pt`, `v1`)."""
    from kyberia.hub.config import hub_config, repo_id

    body, _, revision = ref.removeprefix(PREFIX).partition("@")
    parts = PurePosixPath(body).parts
    if len(parts) < 2:
        raise ValueError(f"Référence de poids invalide : {ref}")
    if parts[0] in hub_config().repos:
        repo, path = repo_id(parts[0]), "/".join(parts[1:])
    else:
        if len(parts) < 3:
            raise ValueError(f"Alias inconnu ou chemin manquant : {ref}")
        repo, path = f"{parts[0]}/{parts[1]}", "/".join(parts[2:])
    return repo, path, revision or None


def resolve_weights(ref: str | None) -> str | None:
    """Chemin local des poids : télécharge si `hf://`, sinon renvoie `ref` tel quel."""
    if not ref or not ref.startswith(PREFIX):
        return ref
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
    except ImportError as e:
        raise ImportError("huggingface_hub manquant : `uv sync --extra hub`") from e
    repo, path, revision = parse_ref(ref)
    try:
        return hf_hub_download(repo_id=repo, filename=path, revision=revision)
    except (EntryNotFoundError, RepositoryNotFoundError) as e:
        raise FileNotFoundError(
            f"{ref} introuvable ({repo}/{path}) : poids pas encore publiés, ou HF_TOKEN sans accès"
        ) from e
