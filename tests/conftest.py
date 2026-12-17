import numpy as np
import pytest

from kyberia.components import load_components
from kyberia.core.types import Frame

load_components()


def make_frames(n: int, h: int = 120, w: int = 160, seed: int = 0) -> list[Frame]:
    rng = np.random.default_rng(seed)
    return [
        Frame(
            image=rng.integers(0, 255, (h, w, 3), dtype=np.uint8), index=i, source="synthetic.mp4"
        )
        for i in range(n)
    ]


@pytest.fixture
def frames() -> list[Frame]:
    return make_frames(6)
