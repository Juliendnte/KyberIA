"""Échantillonnage des images d'entraînement YOLO, par vidéo."""

from pathlib import Path

import pytest
import yaml

from kyberia.models.yolo.model import YoloModel, sample_by_video


def test_every_video_is_sampled():
    images = [Path(f"A_3-2_{i:07d}.jpg") for i in range(20)]
    images += [Path(f"B_set02_{i:07d}.jpg") for i in range(5)]
    kept = [p.stem for p in sample_by_video(images, 10)]
    assert kept == ["A_3-2_0000000", "A_3-2_0000010", "B_set02_0000000"]


@pytest.mark.parametrize("stride", [0, -1, 0.1])
def test_invalid_stride(stride):
    with pytest.raises(ValueError, match="train_stride"):
        sample_by_video([], stride)


def test_dataset_yaml_points_to_sampled_list(tmp_path):
    folder = tmp_path / "images" / "train"
    folder.mkdir(parents=True)
    for i in range(4):
        (folder / f"m_{i:07d}.jpg").touch()
    src = tmp_path / "d.yaml"
    src.write_text("path: .\ntrain: images/train\nval: images/val\n")
    run = tmp_path / "run"
    run.mkdir()

    spec = yaml.safe_load(Path(YoloModel._resolve_dataset_yaml(str(src), run, 2)).read_text())
    names = [Path(p).name for p in Path(spec["train"]).read_text().splitlines()]
    assert names == ["m_0000000.jpg", "m_0000002.jpg"]
    assert spec["val"] == "images/val"

    spec = yaml.safe_load(Path(YoloModel._resolve_dataset_yaml(str(src), run)).read_text())
    assert spec["train"] == "images/train"
