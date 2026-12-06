import numpy as np
import pytest

from kyberia.models.tracknet.model import TrackNetModel, heatmap_to_point


def test_heatmap_to_point_rescales_to_original_size():
    hm = np.zeros((10, 20), dtype=np.float32)
    hm[5, 4] = 0.9
    p = heatmap_to_point(hm, threshold=0.5, orig_wh=(200, 100))
    assert (p.x, p.y, p.label) == (40, 50, "ball")
    assert heatmap_to_point(hm * 0.1, threshold=0.5, orig_wh=(200, 100)) is None


def test_network_shapes_and_predict(frames):
    torch = pytest.importorskip("torch")
    from kyberia.models.tracknet.network import TrackNet, weighted_bce

    net = TrackNet(in_frames=3, out_frames=3)
    y = net(torch.rand(2, 9, 32, 64))
    assert y.shape == (2, 3, 32, 64)
    assert weighted_bce(y, torch.zeros_like(y)).item() >= 0

    model = TrackNetModel(input_size=(32, 64), device="cpu")
    preds = list(model.predict_stream(frames[:5], batch_size=4))
    assert len(preds) == 5  # fenêtre incomplète gérée par padding
