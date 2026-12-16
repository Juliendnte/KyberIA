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


def test_delete_refuses_local_and_bucket(tmp_path):
    with pytest.raises(ValueError, match="s3://"):
        storage.delete(str(tmp_path / "m1.mp4"))
    with pytest.raises(ValueError, match="bucket entier"):
        storage.delete("s3://raw/")


# ------------------------------------------------ suppression après l'inférence


def _match(**kw):
    from kyberia.core.config import MatchConfig

    return MatchConfig(name="m", video="s3://uploads/abc.mp4", output="out", **kw)


@pytest.fixture
def inference_spy(monkeypatch, tmp_path):
    """Remplace téléchargement, pipeline et suppression : on ne regarde que l'ordre des appels."""
    from contextlib import contextmanager

    from kyberia.workflows import match as wf

    calls = []

    @contextmanager
    def local_copy(uri):
        calls.append("copy")
        yield tmp_path / "v.mp4"

    def load_config(*a, **kw):
        calls.append("inference")
        if calls_fail:
            raise RuntimeError("inférence plantée")
        return None

    class FakePipeline:
        @staticmethod
        def from_config(cfg):
            return FakePipeline()

        def run(self):
            pass

    calls_fail = []
    monkeypatch.setattr(wf.storage, "local_copy", local_copy)
    monkeypatch.setattr(wf.storage, "delete", lambda uri: calls.append(f"delete {uri}"))
    monkeypatch.setattr(wf, "load_config", load_config)
    monkeypatch.setattr(wf, "Pipeline", FakePipeline)
    return wf, calls, calls_fail


def test_video_deleted_after_inference(inference_spy, tmp_path):
    wf, calls, _ = inference_spy
    wf.run_inference(_match(delete_video_after_inference=True), tmp_path)
    assert calls == ["copy", "inference", "delete s3://uploads/abc.mp4"]


def test_video_deleted_even_if_inference_fails(inference_spy, tmp_path):
    wf, calls, fail = inference_spy
    fail.append(True)
    with pytest.raises(RuntimeError):
        wf.run_inference(_match(delete_video_after_inference=True), tmp_path)
    assert calls[-1] == "delete s3://uploads/abc.mp4"


def test_video_kept_by_default(inference_spy, tmp_path):
    wf, calls, _ = inference_spy
    wf.run_inference(_match(), tmp_path)
    assert not any(c.startswith("delete") for c in calls)
