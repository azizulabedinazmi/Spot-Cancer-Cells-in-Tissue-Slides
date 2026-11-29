"""Training and inference loops.

One run = one backbone, one seed, one config. Outputs (never overwritten) go to results/<run>/:
meta.json (config, seed, commit, hardware), history.csv (per-epoch), metrics.json (final, with and
without test-time augmentation), preds_<split>_<tta>.npy, and the EMA checkpoint in checkpoints/.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .augment import GpuAugment, d4_views, eval_transform
from .data import ArraySplit, BatchDataset, make_loader
from .metrics import binary_metrics, bootstrap_ci
from .model import EMA, build_model
from .utils import make_run_dir, run_metadata, set_seed, write_json


def cosine_lr(step: int, total: int, warmup: int, base: float, min_ratio: float = 0.01) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def _amp_dtype(device: torch.device) -> torch.dtype:
    # bf16 needs compute capability >= 8 (RTX 30/40); the Kaggle T4 (7.5) uses fp16 + GradScaler.
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict(model: torch.nn.Module, split: ArraySplit, img_size: int, batch_size: int,
            device: torch.device, tta: str = "none", workers: int = 2) -> np.ndarray:
    """Probabilities for every patch. tta='d4' averages the 8 dihedral views (in probability space)."""
    model.eval()
    ds = BatchDataset(split.x_path, None, batch_size, shuffle=False)
    out = np.empty(len(split), dtype=np.float32)
    dtype = _amp_dtype(device)
    for xb, _, idx in make_loader(ds, workers):
        x = eval_transform(xb.to(device, non_blocking=True), img_size)
        views = d4_views(x) if tta == "d4" else [x]
        acc = torch.zeros(x.shape[0], device=device)
        k = 0
        for v in views:
            with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                acc += torch.sigmoid(model(v.contiguous(memory_format=torch.channels_last)).float().squeeze(1))
            k += 1
        out[idx.numpy()] = (acc / k).cpu().numpy()
    return out


def train(cfg: dict, data_dir: str | Path, results_root: str | Path = "results",
          ckpt_root: str | Path = "checkpoints", seed: int = 0, run_name: str | None = None,
          device: str = "cuda", log_every: int = 200) -> Path:
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    run_name = run_name or f"{cfg['name']}_seed{seed}"
    run_dir = make_run_dir(results_root, run_name)
    ckpt_dir = Path(ckpt_root) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = run_metadata(cfg, seed)
    meta["data_dir"] = str(data_dir)
    write_json(run_dir / "meta.json", meta)

    tr, va = ArraySplit(data_dir, "train"), ArraySplit(data_dir, "valid")
    subset = None
    if cfg.get("train_limit"):
        subset = np.random.default_rng(seed).choice(len(tr), int(cfg["train_limit"]), replace=False)
    bs = int(cfg["batch_size"])
    ds = BatchDataset(tr.x_path, tr.y, bs, shuffle=True, seed=seed, subset=subset)
    workers = int(cfg.get("workers", 4))

    model = build_model(cfg["model"], pretrained=cfg.get("pretrained", True),
                        drop_rate=cfg.get("drop_rate", 0.2), drop_path_rate=cfg.get("drop_path_rate", 0.1)).to(dev)
    ema = EMA(model, cfg.get("ema_decay", 0.999)) if cfg.get("ema_decay", 0.999) > 0 else None
    aug = GpuAugment(cfg["img_size"], d4=cfg.get("aug_d4", True), affine=cfg.get("aug_affine", True),
                     hed=cfg.get("aug_hed", 0.05), color=cfg.get("aug_color", 0.1),
                     max_shift_px=cfg.get("max_shift_px", 4.0))
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n_.endswith(".bias") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.get("weight_decay", 0.05)},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.999))
    dtype = _amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and dtype == torch.float16))
    epochs = int(cfg["epochs"])
    steps_per_epoch = len(ds)
    total = epochs * steps_per_epoch
    warmup = int(cfg.get("warmup_epochs", 0.5) * steps_per_epoch)
    smooth = float(cfg.get("label_smoothing", 0.0))

    history, best_auc, step = [], -1.0, 0
    t_start = time.time()
    for epoch in range(epochs):
        model.train()
        ds.set_epoch(epoch)
        t0, run_loss, seen = time.time(), 0.0, 0
        for xb, yb, _ in make_loader(ds, workers):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, total, warmup, cfg["lr"])
            x = aug(xb.to(dev, non_blocking=True))
            y = yb.to(dev, non_blocking=True)
            y_s = y * (1 - smooth) + 0.5 * smooth
            with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                logit = model(x).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y_s)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.get("grad_clip", 1.0):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            if ema is not None:
                ema.update(model)
            run_loss += loss.item() * len(y)
            seen += len(y)
            step += 1
            if log_every and step % log_every == 0:
                ips = seen / (time.time() - t0)
                print(f"ep {epoch} step {step}/{total} loss {run_loss / seen:.4f} {ips:.0f} img/s", flush=True)
        eval_model = ema.module if ema is not None else model
        p_val = predict(eval_model, va, cfg["img_size"], cfg.get("eval_batch_size", 2 * bs), dev, "none", workers)
        m = binary_metrics(va.y, p_val)
        rec = {"epoch": epoch, "train_loss": run_loss / seen, "val_auc": m["auc"], "val_acc": m["acc"],
               "val_nll": m["nll"], "epoch_sec": time.time() - t0, "img_per_sec": seen / (time.time() - t0)}
        history.append(rec)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"== epoch {epoch}: {rec}", flush=True)
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            torch.save({"state_dict": eval_model.state_dict(), "cfg": cfg, "epoch": epoch}, ckpt_dir / "best.pt")
        torch.save({"state_dict": eval_model.state_dict(), "cfg": cfg, "epoch": epoch}, ckpt_dir / "last.pt")
        if cfg.get("max_wall_hours") and (time.time() - t_start) / 3600 > cfg["max_wall_hours"]:
            print("wall-clock budget reached, stopping early", flush=True)
            break

    # final evaluation with the checkpoint selected on validation AUC
    which = cfg.get("select", "best")
    state = torch.load(ckpt_dir / f"{which}.pt", map_location=dev, weights_only=False)
    final = build_model(cfg["model"], pretrained=False, drop_rate=0.0, drop_path_rate=0.0).to(dev)
    final.load_state_dict(state["state_dict"])
    results = {"selected_epoch": state["epoch"], "train_hours": (time.time() - t_start) / 3600}
    splits = ["valid", "test"]
    for split_name in splits:
        sp = ArraySplit(data_dir, split_name)
        for tta in ("none", "d4"):
            p = predict(final, sp, cfg["img_size"], cfg.get("eval_batch_size", 2 * bs), dev, tta, workers)
            np.save(run_dir / f"preds_{split_name}_{tta}.npy", p)
            if sp.y is not None:
                mm = binary_metrics(sp.y, p)
                if split_name == "test":
                    mm.update(bootstrap_ci(sp.y, p, n_boot=cfg.get("n_boot", 1000), seed=seed))
                results[f"{split_name}_{tta}"] = mm
    write_json(run_dir / "metrics.json", results)
    print("final:", {k: (v["auc"] if isinstance(v, dict) else v) for k, v in results.items()}, flush=True)
    return run_dir


def load_checkpoint(path: str | Path, device: str = "cuda") -> tuple[torch.nn.Module, dict]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=dev, weights_only=False)
    cfg = state["cfg"]
    model = build_model(cfg["model"], pretrained=False, drop_rate=0.0, drop_path_rate=0.0).to(dev)
    model.load_state_dict(state["state_dict"])
    return model.eval(), cfg
