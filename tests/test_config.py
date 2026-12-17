from pathlib import Path

import pytest
from pydantic import ValidationError

from kyberia.core.config import (
    AnalysisConfig,
    ExperimentConfig,
    MatchConfig,
    PipelineConfig,
    load_config,
)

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


@pytest.mark.parametrize("path", sorted((CONFIGS / "analysis").glob("*.yaml")))
def test_shipped_analysis_configs_are_valid(path):
    from kyberia.analysis import AnalysisPipeline

    AnalysisPipeline.from_config(load_config(path, AnalysisConfig))  # vérifie aussi l'ordre


@pytest.mark.parametrize("path", sorted((CONFIGS / "matches").glob("*.yaml")))
def test_shipped_match_configs_are_valid(path):
    from kyberia.analysis.court import CourtCalibrations

    CourtCalibrations.from_config(load_config(path, MatchConfig).court)


def test_variables(tmp_path):
    (tmp_path / "p.yaml").write_text(
        "vars: {video: a.mp4, n: 5}\nname: p\n"
        "source: {name: video, params: {path: '${video}', max_frames: '${n}'}}\n"
        "steps: [{name: save, params: {output_dir: 'out/${video}'}}]\n"
    )
    cfg = load_config(tmp_path / "p.yaml", PipelineConfig, variables={"video": "b.mp4"})
    assert cfg.source.params == {"path": "b.mp4", "max_frames": 5}  # type conservé
    assert cfg.steps[0].params["output_dir"] == "out/b.mp4"
    (tmp_path / "bad.yaml").write_text("name: p\nsource: {name: '${nope}'}\n")
    with pytest.raises(KeyError, match="nope"):
        load_config(tmp_path / "bad.yaml", PipelineConfig)


def test_gesture_labels_target_dataset_classes():
    """Les gestes renommés dans l'analyse doivent exister dans le dataset de gestes."""
    import yaml

    names = set(yaml.safe_load((CONFIGS / "datasets/gestures.yaml").read_text())["names"].values())
    cfg = load_config(CONFIGS / "analysis/default.yaml", AnalysisConfig)
    step = next(s for s in cfg.steps if s.name == "assign_actions")
    assert set(step.params["gesture_labels"].values()) <= names
    complexes = next(s for s in cfg.steps if s.name == "complexes")
    assert set(complexes.params["gesture_complexes"]) <= names
