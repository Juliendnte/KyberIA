"""TrackNet de l'ancienne équipe, réécrit en PyTorch (poids Keras convertis)."""

import numpy as np
import pytest

from kyberia.core.types import Frame
from kyberia.models.tracknet.keras_compat import (
    CONV_CHANNELS,
    TrackNetKerasModel,
    build_network,
    state_dict_from_keras,
)

torch = pytest.importorskip("torch")


def fake_keras_weights(seed: int = 0):
    rng = np.random.default_rng(seed)
    convs = [
        (rng.normal(size=(3, 3, i, o)).astype(np.float32), rng.normal(size=o).astype(np.float32))
        for i, o in CONV_CHANNELS
    ] + [(rng.normal(size=(1, 1, 64, 1)).astype(np.float32), np.zeros(1, np.float32))]
    bns = [
        tuple(rng.uniform(0.5, 1.5, size=o).astype(np.float32) for _ in range(4))
        for _, o in CONV_CHANNELS
    ]
    return convs, bns


def test_state_dict_matches_network_and_keras_layout():
    convs, bns = fake_keras_weights()
    state = state_dict_from_keras(convs, bns)
    net = build_network()
    net.load_state_dict(state)  # strict : mêmes clés, mêmes formes
    # Keras HxWxInxOut -> PyTorch OutxInxHxW
    assert torch.equal(net.enc1[0].weight[5, 2], torch.from_numpy(convs[0][0][:, :, 2, 5]))
    assert net.enc1[1].eps == 1e-3
    assert net(torch.rand(1, 9, 180, 320)).shape == (1, 180, 320)


def test_rejects_wrong_layers():
    convs, bns = fake_keras_weights()
    with pytest.raises(ValueError, match="11 convolutions"):
        state_dict_from_keras(convs[:-1], bns)


def test_sliding_window(tmp_path):
    weights = tmp_path / "w.pt"
    torch.save(state_dict_from_keras(*fake_keras_weights()), weights)
    model = TrackNetKerasModel(str(weights), input_size=(36, 64), threshold=0.0, device="cpu")
    rng = np.random.default_rng(1)
    frames = [
        Frame(image=rng.integers(0, 255, (72, 128, 3), dtype=np.uint8), index=i) for i in range(7)
    ]
    out = list(model.predict_stream(frames, batch_size=4))
    assert [f.index for f, _ in out] == list(range(7))
    # 2 premières frames sans prédiction, puis une par frame, y compris d'un batch à l'autre.
    assert [len(p.points) for _, p in out] == [0, 0, 1, 1, 1, 1, 1]
    # Frame 4 = triplet (2, 3, 4), qu'elle soit au milieu d'un batch ou seule.
    alone = list(model.predict_stream(frames[2:5], batch_size=8))[-1][1].points[0]
    assert (alone.x, alone.y, alone.score) == pytest.approx(
        (out[4][1].points[0].x, out[4][1].points[0].y, out[4][1].points[0].score)
    )
