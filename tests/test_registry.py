import pytest

from kyberia.core.registry import MODELS, SOURCES, STEPS, Registry


def test_register_and_build():
    reg = Registry("thing")

    @reg.register("a")
    class A:
        def __init__(self, x: int = 1):
            self.x = x

    assert reg.build("a", x=3).x == 3
    assert "a" in reg and reg.names() == ["a"]


def test_duplicate_and_unknown_names_fail():
    reg = Registry("thing")
    reg.register("a")(type("A", (), {}))
    with pytest.raises(KeyError, match="déjà enregistré"):
        reg.register("a")(type("B", (), {}))
    with pytest.raises(KeyError, match="Disponibles : a"):
        reg.get("zzz")


def test_project_components_are_registered():
    assert {"yolo", "tracknet"} <= set(MODELS.names())
    assert {"video", "image_dir"} <= set(SOURCES.names())
    assert {"resize", "blur_filter", "deduplicate", "save_frames", "infer"} <= set(STEPS.names())
