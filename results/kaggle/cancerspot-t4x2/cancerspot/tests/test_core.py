import numpy as np
import torch

from cancerspot.augment import HED_FROM_RGB, RGB_FROM_HED, GpuAugment, d4_views, hed_jitter, to_float
from cancerspot.gradcam import centre_mass_ratio
from cancerspot.metrics import binary_metrics, fast_auc
from cancerspot.model import EMA


def test_hed_roundtrip_is_identity_without_jitter():
    x = torch.rand(4, 3, 8, 8) * 0.9 + 0.05
    y = hed_jitter(x, sigma=0.0, bias=0.0)
    assert torch.allclose(x, y, atol=1e-4)
    assert torch.allclose(HED_FROM_RGB @ RGB_FROM_HED, torch.eye(3), atol=1e-5)


def test_d4_views_are_eight_distinct_and_contain_identity():
    x = torch.arange(16.0).view(1, 1, 4, 4)
    views = [v.flatten() for v in d4_views(x)]
    assert len(views) == 8
    assert torch.equal(views[0], x.flatten())
    assert len({tuple(v.tolist()) for v in views}) == 8


def test_gpu_augment_shapes():
    xb = torch.randint(0, 256, (5, 96, 96, 3), dtype=torch.uint8)
    out = GpuAugment(192)(xb)
    assert out.shape == (5, 3, 192, 192)
    assert torch.isfinite(out).all()
    assert to_float(xb).max() <= 1.0


def test_fast_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.round(rng.random(500), 2)  # with ties
    assert abs(fast_auc(y, p) - binary_metrics(y, p)["auc"]) < 1e-12


def test_centre_mass_ratio_uniform_and_centred():
    u = np.ones((1, 96, 96))
    assert abs(centre_mass_ratio(u)[0] - 1 / 9) < 1e-9
    c = np.zeros((1, 96, 96))
    c[0, 40:50, 40:50] = 1
    assert centre_mass_ratio(c)[0] == 1.0


def test_ema_tracks_weights():
    m = torch.nn.Linear(2, 1)
    ema = EMA(m, decay=0.5)
    with torch.no_grad():
        m.weight.fill_(1.0)
    for _ in range(50):
        ema.update(m)
    assert torch.allclose(ema.module.weight, torch.ones_like(m.weight), atol=1e-3)
