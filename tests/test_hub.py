import pytest

from kyberia import storage
from kyberia.hub.config import hub_config, repo_id
from kyberia.hub.jobs import build_command
from kyberia.hub.weights import parse_ref, resolve_weights


def test_hub_config_is_valid():
    cfg = hub_config()
    assert {"dev", "prod"} <= set(cfg.repos)
    assert "HF_TOKEN_WRITE" not in cfg.job.secrets  # le token d'écriture ne quitte pas la machine


def test_parse_ref_with_alias_and_revision():
    assert parse_ref("hf://dev/yolo/best.pt") == (repo_id("dev"), "yolo/best.pt", None)
    assert parse_ref("hf://prod/a/b.pt@v1.0") == (repo_id("prod"), "a/b.pt", "v1.0")
    assert parse_ref("hf://org/repo/w.pt") == ("org/repo", "w.pt", None)
    with pytest.raises(ValueError):
        parse_ref("hf://dev")


def test_local_weights_pass_through():
    assert resolve_weights("runs/x/best.pt") == "runs/x/best.pt"
    assert resolve_weights(None) is None


def test_job_command_pins_commit():
    cmd = build_command(["match", "s3://b/m 1.yaml"], "abc123")
    assert "git checkout --quiet abc123" in cmd
    assert cmd.endswith("kyberia match 's3://b/m 1.yaml'")


def test_storage_uris(tmp_path):
    assert storage.split_uri("s3://bucket/a/b.mp4") == ("bucket", "a/b.mp4")
    assert not storage.is_remote(tmp_path) and storage.fetch(tmp_path) == tmp_path
