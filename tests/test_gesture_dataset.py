"""Conversion des annotations de gestes vers YOLO (scripts/convert_gesture_annotations.py)."""

import importlib.util
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "convert_gesture_annotations", ROOT / "scripts/convert_gesture_annotations.py"
)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

DATASET = yaml.safe_load((ROOT / "configs/datasets/gestures.yaml").read_text())


def rows(*boxes):
    cols = ["x1", "y1", "x2", "y2", "class_id"]
    return pd.DataFrame([dict(zip(cols, b, strict=True)) for b in boxes])


def test_boxes_clipped_to_image():
    # Déborde à gauche (x1 = -8) et en bas (y2 = 1109 > 1080).
    (line,) = convert.yolo_lines(rows((-8, 836, 330, 1109, 2)), 1920, 1080)
    cls, cx, cy, w, h = line.split()
    assert cls == "2"
    assert float(cx) - float(w) / 2 >= 0 and float(cy) + float(h) / 2 <= 1 + 1e-6
    assert abs(float(w) - 330 / 1920) < 1e-6 and abs(float(h) - (1080 - 836) / 1080) < 1e-6


def test_box_outside_image_dropped():
    assert convert.yolo_lines(rows((1930, 10, 1990, 50, 0), (10, 10, 50, 50, 1)), 1920, 1080) == [
        "1 0.015625 0.027778 0.020833 0.037037"
    ]


def test_freeball_ignored_and_classes_valid():
    df = pd.DataFrame(
        {"class_label": ["serve", "freeball", "defense_freeball"], "class_id": [0, 11, 10]}
    )
    kept = convert.drop_ignored(df, DATASET)
    assert list(kept["class_label"]) == ["serve", "defense_freeball"]
    convert.check_classes(kept, DATASET)  # ne lève pas : id 11 n'existe plus
