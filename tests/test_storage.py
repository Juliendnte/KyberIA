"""Copie locale des vidéos : cache en dev, rien de gardé en prod (RGPD)."""

from pathlib import Path

import pytest

from kyberia import storage


@pytest.fixture
def fake_download(monkeypatch):
    """Remplace le téléchargement Garage par l'écriture d'un faux fichier."""

    def fetch(uri, cache_dir=storage.CACHE_DIR):
        bucket, key = storage.split_uri(str(uri))
        local = Path(cache_dir) / bucket / key
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"video")
        return local

    monkeypatch.setattr(storage, "fetch", fetch)


def test_local_path_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("KYBERIA_ENV", "prod")
    video = tmp_path / "m1.mp4"
    video.write_bytes(b"video")
    with storage.local_copy(video) as path:
        assert path == video
    assert video.exists()  # fichier de l'utilisateur : jamais supprimé par nous


def test_prod_deletes_copy(fake_download, monkeypatch):
    monkeypatch.setenv("KYBERIA_ENV", "prod")
    with storage.local_copy("s3://raw/m1.mp4") as path:
        assert path.read_bytes() == b"video"
        assert storage.CACHE_DIR.resolve() not in path.resolve().parents
    assert not path.exists() and not path.parent.parent.exists()


def test_prod_deletes_copy_on_error(fake_download, monkeypatch):
    monkeypatch.setenv("KYBERIA_ENV", "prod")
    with pytest.raises(RuntimeError), storage.local_copy("s3://raw/m1.mp4") as path:
        raise RuntimeError("analyse plantée")
    assert not path.exists()


def test_dev_keeps_cache(fake_download, monkeypatch, tmp_path):
    monkeypatch.delenv("KYBERIA_ENV", raising=False)
    monkeypatch.setattr(storage, "CACHE_DIR", tmp_path)
    with storage.local_copy("s3://raw/m1.mp4") as path:
        pass
    assert path == tmp_path / "raw" / "m1.mp4" and path.exists()


def test_invalid_env(monkeypatch):
    monkeypatch.setenv("KYBERIA_ENV", "production")
    with pytest.raises(ValueError, match="KYBERIA_ENV"):
        storage.environment()
