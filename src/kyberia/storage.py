"""Accès uniforme aux fichiers locaux et au stockage objet Garage (compatible S3).

Partout où le projet attend un chemin (vidéo, description de match, dossier de sortie),
on peut donner une URI `s3://bucket/cle`. `fetch` la rapatrie dans un cache local,
`push` y renvoie un fichier ou un dossier. Les chemins locaux passent tels quels.

En production (`KYBERIA_ENV=prod`), les vidéos ne sont jamais gardées : `local_copy` les
télécharge dans un dossier temporaire supprimé à la fin, même si l'analyse plante (RGPD,
voir docs/storage.md). En dev, le cache évite de retélécharger plusieurs Go à chaque relance.

Les données (vidéos, annotations, résultats) vivent dans Garage, JAMAIS sur Hugging Face
(décision d'équipe) : HF ne reçoit que des poids de modèles.

Variables d'environnement (.env) :
    S3_ENDPOINT_URL        ex. http://localhost:3900
    S3_ACCESS_KEY_ID       clé Garage (GK...)
    S3_SECRET_ACCESS_KEY
    S3_REGION              `garage` par défaut (doit égaler s3_region de garage.toml)
    KYBERIA_ENV            `dev` (défaut, cache gardé) ou `prod` (aucune copie gardée)
    KYBERIA_CACHE          dossier du cache de dev, `data/cache` par défaut
"""

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from kyberia.utils.logging import get_logger

log = get_logger(__name__)

CACHE_DIR = Path(os.environ.get("KYBERIA_CACHE", "data/cache"))
ENVIRONMENTS = ("dev", "prod")


def environment() -> str:
    """`dev` ou `prod`, lu dans `KYBERIA_ENV` (`dev` par défaut)."""
    env = os.environ.get("KYBERIA_ENV", "dev").strip().lower()
    if env not in ENVIRONMENTS:
        raise ValueError(f"KYBERIA_ENV={env!r} invalide : attendu {' ou '.join(ENVIRONMENTS)}")
    return env


def is_remote(uri: str | Path) -> bool:
    return str(uri).startswith("s3://")


def split_uri(uri: str) -> tuple[str, str]:
    """`s3://bucket/a/b.mp4` -> (`bucket`, `a/b.mp4`)."""
    bucket, _, key = str(uri).removeprefix("s3://").partition("/")
    if not bucket:
        raise ValueError(f"URI S3 invalide : {uri}")
    return bucket, key


@cache
def s3_client():
    try:
        import boto3
        from botocore.config import Config
    except ImportError as e:
        raise ImportError("boto3 manquant : `uv sync --extra storage`") from e
    missing = [
        v
        for v in ("S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")
        if not os.environ.get(v)
    ]
    if missing:
        raise OSError(
            f"Variables manquantes pour Garage : {', '.join(missing)} (voir .env.example)"
        )
    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"],
        region_name=os.environ.get("S3_REGION", "garage"),
        # Garage ne gère pas les sous-domaines par bucket : adressage par chemin.
        config=Config(s3={"addressing_style": "path"}),
    )


def fetch(uri: str | Path, cache_dir: Path = CACHE_DIR) -> Path:
    """Chemin local du fichier ; télécharge d'abord s'il est sur Garage (une seule fois)."""
    if not is_remote(uri):
        return Path(uri)
    bucket, key = split_uri(str(uri))
    local = cache_dir / bucket / key
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        log.info("Téléchargement %s -> %s", uri, local)
        tmp = local.with_suffix(local.suffix + ".part")
        s3_client().download_file(bucket, key, str(tmp))
        tmp.rename(local)
    return local


@contextmanager
def local_copy(uri: str | Path, keep: bool | None = None) -> Iterator[Path]:
    """Copie locale d'un fichier, le temps du bloc `with`.

    Chemin local : rendu tel quel, jamais supprimé (il n'est pas à nous).
    URI `s3://` : gardée dans le cache si `keep`, sinon téléchargée dans un dossier
    temporaire supprimé à la sortie du bloc, exception comprise.
    `keep=None` : cache en dev, dossier temporaire en prod.
    """
    if not is_remote(uri):
        yield Path(uri)
        return
    if keep is None:
        keep = environment() == "dev"
    if keep:
        yield fetch(uri, CACHE_DIR)
        return
    # TMPDIR permet de pointer vers un disque assez grand pour une vidéo de match.
    with tempfile.TemporaryDirectory(prefix="kyberia-") as tmp:
        yield fetch(uri, Path(tmp))
        log.info("Copie temporaire de %s supprimée", uri)


def push(local: str | Path, uri: str) -> None:
    """Envoie un fichier, ou tout un dossier (récursif), vers `s3://bucket/prefixe`."""
    local = Path(local)
    bucket, prefix = split_uri(uri)
    files = [local] if local.is_file() else sorted(p for p in local.rglob("*") if p.is_file())
    for f in files:
        key = (
            prefix if local.is_file() else f"{prefix.rstrip('/')}/{f.relative_to(local).as_posix()}"
        )
        log.info("Envoi %s -> s3://%s/%s", f, bucket, key)
        s3_client().upload_file(str(f), bucket, key)


def delete(uri: str) -> None:
    """Supprime un objet `s3://bucket/cle`. Refuse les chemins locaux : pas à nous."""
    if not is_remote(uri):
        raise ValueError(f"delete ne supprime que des objets s3:// : {uri}")
    bucket, key = split_uri(uri)
    if not key:
        raise ValueError(f"URI sans clé, refus de toucher au bucket entier : {uri}")
    log.info("Suppression de %s", uri)
    s3_client().delete_object(Bucket=bucket, Key=key)


def list_keys(uri: str) -> list[str]:
    bucket, prefix = split_uri(uri)
    paginator = s3_client().get_paginator("list_objects_v2")
    return [
        o["Key"]
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix)
        for o in page.get("Contents", [])
    ]
