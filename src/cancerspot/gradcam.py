"""Grad-CAM (Selvaraju et al. 2017) for timm models, plus two quantitative checks.

Grad-CAM for the single tumour logit z and the last feature map A (C x h x w):
    w_c = mean_{i,j} dz/dA_c[i,j],   CAM = ReLU(sum_c w_c A_c),
then bilinearly upsampled to the 96x96 patch. We use timm's `forward_features` / `forward_head`
split, so no hooks are needed and the same code works for ConvNeXt, EfficientNet, ResNet, DenseNet.

Checks
1. Centre-mass ratio: share of CAM mass inside the central 32x32 window, which is exactly the
   region that defines the PCam label. A spatially uniform map gives 1/9 = 0.111.
2. Model-randomisation sanity check (Adebayo et al. 2018): CAMs from the trained network should
   differ from CAMs of the same architecture with random weights. We report the mean Spearman
   rank correlation between the two; a value near 1 would mean the explanation ignores learning.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .augment import eval_transform

CENTER = slice(32, 64)


def gradcam(model: torch.nn.Module, xb_uint8: torch.Tensor, img_size: int, device: torch.device,
            target: str = "tumour") -> tuple[np.ndarray, np.ndarray]:
    """Returns (cams [N,96,96] in [0,1], probabilities [N]). target='tumour' explains logit z,
    target='normal' explains -z (evidence against tumour)."""
    model.eval()
    x = eval_transform(xb_uint8.to(device), img_size).float()
    with torch.enable_grad():
        feats = model.forward_features(x)
        if feats.ndim != 4:
            raise ValueError("Grad-CAM needs a spatial feature map (CNN backbone)")
        feats.retain_grad()
        logit = model.forward_head(feats).squeeze(1)
        score = logit if target == "tumour" else -logit
        model.zero_grad(set_to_none=True)
        score.sum().backward()
    grads = feats.grad  # N,C,h,w
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=96, mode="bilinear", align_corners=False).squeeze(1)
    cam = cam.detach()
    mx = cam.flatten(1).max(1).values.view(-1, 1, 1)
    cam = torch.where(mx > 0, cam / mx.clamp(min=1e-12), torch.zeros_like(cam))
    return cam.cpu().numpy(), torch.sigmoid(logit.detach()).cpu().numpy()


def centre_mass_ratio(cams: np.ndarray) -> np.ndarray:
    tot = cams.sum(axis=(1, 2))
    ctr = cams[:, CENTER, CENTER].sum(axis=(1, 2))
    return np.where(tot > 0, ctr / np.maximum(tot, 1e-12), np.nan)


def randomisation_spearman(cams_a: np.ndarray, cams_b: np.ndarray) -> np.ndarray:
    out = np.empty(len(cams_a))
    for i in range(len(cams_a)):
        a, b = cams_a[i].ravel(), cams_b[i].ravel()
        out[i] = np.nan if (a.std() == 0 or b.std() == 0) else spearmanr(a, b).statistic
    return out
