"""Backbone factory and a weight EMA."""

from __future__ import annotations

import copy

import timm
import torch


def build_model(name: str, pretrained: bool = True, drop_rate: float = 0.2,
                drop_path_rate: float = 0.1) -> torch.nn.Module:
    """Any timm image model with a single logit (binary: tumour in the centre 32x32 or not)."""
    kwargs = dict(pretrained=pretrained, num_classes=1, drop_rate=drop_rate)
    if drop_path_rate > 0:
        kwargs["drop_path_rate"] = drop_path_rate
    try:
        model = timm.create_model(name, **kwargs)
    except TypeError:  # some architectures have no stochastic depth
        kwargs.pop("drop_path_rate", None)
        model = timm.create_model(name, **kwargs)
    return model.to(memory_format=torch.channels_last)


class EMA:
    """Exponential moving average of parameters (buffers are copied).

    theta_ema <- d * theta_ema + (1 - d) * theta, with warm-up d_t = min(d, (1 + t) / (10 + t))
    so the average is not dominated by the random head at the start.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.steps = decay, 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1 - d)
            else:
                v.copy_(src)
