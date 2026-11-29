"""Batch augmentation on the GPU.

Why on the GPU: a 96x96 patch is tiny, so a CPU pipeline (decode, PIL ops, collate) becomes the
bottleneck long before a laptop GPU is saturated. Here the CPU only hands over uint8 bytes.

Train pipeline (per sample, all random):
1. Dihedral group D4: horizontal flip, vertical flip, transpose. Tissue has no canonical
   orientation, so all 8 rotations/reflections are label-preserving.
2. One affine warp with reflection padding that combines a free rotation, a mild scale and a small
   shift (<= `max_shift_px` in the 96 px frame) and the upscale to `img_size`. The shift is kept
   small because the label is defined by the central 32x32 region only.
3. HED stain jitter (Tellez et al. 2019): move to optical density, project on the H&E-DAB stain
   basis of Ruifrok and Johnston (2001), scale and shift each stain channel, project back.
4. Brightness / contrast / saturation jitter, then ImageNet normalisation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Stain basis rows: haematoxylin, eosin, DAB. Values of skimage.color.rgb_from_hed (Ruifrok & Johnston),
# rows normalised to unit length.
RGB_FROM_HED = torch.tensor(
    [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=torch.float32
)
RGB_FROM_HED = RGB_FROM_HED / RGB_FROM_HED.norm(dim=1, keepdim=True)
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)


def to_float(xb: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC -> float NCHW in [0, 1]."""
    return xb.permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def random_d4(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    m = lambda: (torch.rand(b, 1, 1, 1, device=x.device) < 0.5)  # noqa: E731
    x = torch.where(m(), x.flip(3), x)
    x = torch.where(m(), x.flip(2), x)
    x = torch.where(m(), x.transpose(2, 3), x)
    return x


def random_affine_resize(x: torch.Tensor, img_size: int, max_rot_deg: float = 180.0,
                         scale: tuple[float, float] = (0.9, 1.1), max_shift_px: float = 4.0) -> torch.Tensor:
    b, _, h, _ = x.shape
    dev = x.device
    ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(max_rot_deg)
    s = torch.empty(b, device=dev).uniform_(*scale)
    # affine_grid works in normalised coords [-1, 1]; one pixel = 2 / h
    t = (torch.rand(b, 2, device=dev) * 2 - 1) * (2.0 * max_shift_px / h)
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack(
        [torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, (b, 3, img_size, img_size), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def hed_jitter(x: torch.Tensor, sigma: float = 0.05, bias: float = 0.05) -> torch.Tensor:
    b = x.shape[0]
    dev = x.device
    od = -torch.log(x.clamp(min=1e-3))  # optical density, NCHW
    stains = torch.einsum("nchw,cd->ndhw", od, HED_FROM_RGB.to(dev))
    alpha = torch.empty(b, 3, 1, 1, device=dev).uniform_(1 - sigma, 1 + sigma)
    beta = torch.empty(b, 3, 1, 1, device=dev).uniform_(-bias, bias)
    stains = stains * alpha + beta
    od = torch.einsum("ndhw,dc->nchw", stains, RGB_FROM_HED.to(dev))
    return torch.exp(-od).clamp_(0, 1)


def color_jitter(x: torch.Tensor, brightness: float = 0.1, contrast: float = 0.1,
                 saturation: float = 0.1) -> torch.Tensor:
    b = x.shape[0]
    dev = x.device
    f = lambda a: torch.empty(b, 1, 1, 1, device=dev).uniform_(1 - a, 1 + a)  # noqa: E731
    x = x * f(brightness)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * f(contrast) + mean
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - gray) * f(saturation) + gray
    return x.clamp_(0, 1)


class GpuAugment:
    def __init__(self, img_size: int, d4: bool = True, affine: bool = True, hed: float = 0.05,
                 color: float = 0.1, max_shift_px: float = 4.0):
        self.img_size, self.d4, self.affine = img_size, d4, affine
        self.hed, self.color, self.max_shift_px = hed, color, max_shift_px

    @torch.no_grad()
    def __call__(self, xb_uint8: torch.Tensor) -> torch.Tensor:
        x = to_float(xb_uint8)
        if self.d4:
            x = random_d4(x)
        if self.hed > 0:
            x = hed_jitter(x, self.hed, self.hed)
        if self.color > 0:
            x = color_jitter(x, self.color, self.color, self.color)
        if self.affine:
            x = random_affine_resize(x, self.img_size, max_shift_px=self.max_shift_px)
        elif x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=self.img_size, mode="bilinear", align_corners=False)
        return normalize(x).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def eval_transform(xb_uint8: torch.Tensor, img_size: int) -> torch.Tensor:
    x = to_float(xb_uint8)
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=img_size, mode="bilinear", align_corners=False)
    return normalize(x).contiguous(memory_format=torch.channels_last)


def d4_views(x: torch.Tensor):
    """Yield the 8 dihedral transforms of an NCHW batch (identity first)."""
    for t in (False, True):
        xt = x.transpose(2, 3) if t else x
        for k in range(4):
            yield torch.rot90(xt, k, dims=(2, 3))
