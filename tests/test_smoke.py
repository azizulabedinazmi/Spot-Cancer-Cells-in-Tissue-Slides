"""End-to-end smoke test on synthetic data (< 1 min on CPU): train, predict with TTA, Grad-CAM."""

import numpy as np
import torch

from cancerspot.engine import load_checkpoint, train
from cancerspot.gradcam import gradcam
from cancerspot.utils import read_json


def _fake_split(d, split, n, rng):
    y = rng.integers(0, 2, n).astype(np.uint8)
    x = rng.integers(0, 200, (n, 96, 96, 3)).astype(np.uint8)
    x[y == 1, 32:64, 32:64, 0] = 255  # a learnable "tumour" in the centre window
    np.save(d / f"{split}_x.npy", x)
    np.save(d / f"{split}_y.npy", y)


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"
    data.mkdir()
    for s, n in (("train", 256), ("valid", 64), ("test", 64)):
        _fake_split(data, s, n, rng)
    cfg = dict(name="smoke", model="resnet18", pretrained=False, img_size=64, epochs=1, batch_size=32,
               eval_batch_size=64, lr=1e-3, workers=0, n_boot=20, ema_decay=0.9)
    run = train(cfg, data, tmp_path / "results", tmp_path / "ckpt", seed=0, device="cpu", log_every=0)
    m = read_json(run / "metrics.json")
    assert {"valid_none", "valid_d4", "test_none", "test_d4"} <= set(m)
    assert 0.0 <= m["test_d4"]["auc"] <= 1.0
    model, cfg2 = load_checkpoint(tmp_path / "ckpt" / "smoke_seed0" / "best.pt", device="cpu")
    xb = torch.from_numpy(np.load(data / "test_x.npy")[:4])
    cams, p = gradcam(model, xb, cfg2["img_size"], torch.device("cpu"))
    assert cams.shape == (4, 96, 96) and p.shape == (4,)
