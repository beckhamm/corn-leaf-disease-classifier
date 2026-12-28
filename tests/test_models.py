import numpy as np
import torch

from leafnet import cnn, handcrafted


def test_handcrafted_features_are_finite():
    img = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    f = handcrafted.image_features(img)
    assert f.ndim == 1 and np.isfinite(f).all()


def test_cnn_shapes_and_one_training_run():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 255, (24, 32, 32, 3), dtype=np.uint8)
    y = np.repeat(np.arange(4), 6)
    model, hist = cnn.train_cnn(x, y, x[:8], y[:8], epochs=1, batch_size=8, log=lambda *_: None)
    assert len(hist) == 1
    p = cnn.predict(model, x[:5])
    assert p.shape == (5, 4) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert cnn.embeddings(model, x[:3]).shape == (3, 256)
    cam = cnn.grad_cam(model, x[0], target=1)
    assert cam.shape == (32, 32) and 0 <= cam.min() and cam.max() <= 1


def test_parameter_count_is_small():
    n = sum(p.numel() for p in cnn.LeafNet().parameters())
    assert n < 1_500_000
    with torch.no_grad():
        assert cnn.LeafNet()(torch.zeros(2, 3, 128, 128)).shape == (2, 4)
