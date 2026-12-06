from pathlib import Path

import pytest
from pydantic import ValidationError

from kyberia.core.config import ExperimentConfig, PipelineConfig, load_config

CONFIGS = Path(__file__).parents[1] / "configs"


def test_base_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("output_dir: out\ntrain: {epochs: 10, seed: 1}\n")
    (tmp_path / "exp.yaml").write_text(
        "_base_: base.yaml\nname: e\nmodel: {name: yolo}\ndata: {path: d}\ntrain: {epochs: 20}\n"
    )
    cfg = load_config(
        tmp_path / "exp.yaml", ExperimentConfig, ["train.lr=0.5", "model.params.imgsz=320"]
    )
    assert cfg.output_dir == "out"
    assert cfg.train.epochs == 20 and cfg.train.seed == 1 and cfg.train.lr == 0.5
    assert cfg.model.params == {"imgsz": 320}


def test_unknown_key_is_rejected(tmp_path):
    (tmp_path / "bad.yaml").write_text("name: e\nmodel: {name: yolo}\ndata: {path: d}\nepoch: 3\n")
    with pytest.raises(ValidationError):
        load_config(tmp_path / "bad.yaml", ExperimentConfig)


@pytest.mark.parametrize("path", sorted((CONFIGS / "experiments").glob("[!_]*.yaml")))
def test_shipped_experiment_configs_are_valid(path):
    load_config(path, ExperimentConfig)


@pytest.mark.parametrize("path", sorted((CONFIGS / "pipelines").glob("*.yaml")))
def test_shipped_pipeline_configs_are_valid(path):
    load_config(path, PipelineConfig)
