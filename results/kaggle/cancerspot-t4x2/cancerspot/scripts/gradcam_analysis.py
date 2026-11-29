"""Grad-CAM analysis of one trained run on PCam test patches.

    python scripts/gradcam_analysis.py --ckpt checkpoints/<run>/best.pt --data data/pcam --out results/gradcam_<run>

Writes metrics.json (centre-mass ratio by class and correctness, randomisation check) and
examples.npz (images, CAMs, labels, probabilities for the figure script).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from cancerspot.data import ArraySplit
from cancerspot.engine import load_checkpoint
from cancerspot.gradcam import centre_mass_ratio, gradcam, randomisation_spearman
from cancerspot.model import build_model
from cancerspot.utils import make_run_dir, set_seed, write_json


def summarise(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    return {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)), "n": int(len(v))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-class", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(a.ckpt)
    rand_model = build_model(cfg["model"], pretrained=False, drop_rate=0.0, drop_path_rate=0.0).to(dev).eval()

    te = ArraySplit(a.data, "test")
    rng = np.random.default_rng(a.seed)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(te.y == c), a.n_per_class, replace=False) for c in (0, 1)]))
    cams, cams_rand, probs = [], [], []
    for i in range(0, len(idx), a.batch):
        xb = torch.from_numpy(np.ascontiguousarray(te.x[idx[i : i + a.batch]]))
        c, p = gradcam(model, xb, cfg["img_size"], dev)
        cr, _ = gradcam(rand_model, xb, cfg["img_size"], dev)
        cams.append(c), cams_rand.append(cr), probs.append(p)
    cams, cams_rand, probs = np.concatenate(cams), np.concatenate(cams_rand), np.concatenate(probs)
    y = te.y[idx].astype(int)
    pred = (probs >= 0.5).astype(int)
    ratio = centre_mass_ratio(cams)
    ratio_rand = centre_mass_ratio(cams_rand)
    rho = randomisation_spearman(cams, cams_rand)

    out = make_run_dir(Path(a.out).parent, Path(a.out).name)
    res = {
        "ckpt": a.ckpt, "model": cfg["model"], "img_size": cfg["img_size"], "n": int(len(idx)),
        "uniform_baseline": 1 / 9,
        "centre_ratio_all": summarise(ratio),
        "centre_ratio_tumour_tp": summarise(ratio[(y == 1) & (pred == 1)]),
        "centre_ratio_tumour_fn": summarise(ratio[(y == 1) & (pred == 0)]) if ((y == 1) & (pred == 0)).any() else None,
        "centre_ratio_normal_tn": summarise(ratio[(y == 0) & (pred == 0)]),
        "centre_ratio_normal_fp": summarise(ratio[(y == 0) & (pred == 1)]) if ((y == 0) & (pred == 1)).any() else None,
        "centre_ratio_random_weights": summarise(ratio_rand),
        "randomisation_spearman": summarise(rho),
        "share_tp_centre_above_uniform": float((ratio[(y == 1) & (pred == 1)] > 1 / 9).mean()),
    }
    write_json(out / "metrics.json", res)
    # examples for the figure: confident TP, TN, and the most confident errors
    order = {
        "tp": np.flatnonzero((y == 1) & (pred == 1))[np.argsort(-probs[(y == 1) & (pred == 1)])][:6],
        "tn": np.flatnonzero((y == 0) & (pred == 0))[np.argsort(probs[(y == 0) & (pred == 0)])][:6],
        "fp": np.flatnonzero((y == 0) & (pred == 1))[np.argsort(-probs[(y == 0) & (pred == 1)])][:3],
        "fn": np.flatnonzero((y == 1) & (pred == 0))[np.argsort(probs[(y == 1) & (pred == 0)])][:3],
    }
    pick = np.concatenate([order[k] for k in ("tp", "tn", "fp", "fn")]).astype(int)
    kinds = np.concatenate([[k] * len(order[k]) for k in ("tp", "tn", "fp", "fn")])
    np.savez_compressed(out / "examples.npz", images=te.x[idx[pick]], cams=cams[pick], cams_rand=cams_rand[pick],
                        y=y[pick], p=probs[pick], kind=kinds, test_index=idx[pick])
    np.save(out / "centre_ratio.npy", ratio)
    np.save(out / "labels.npy", y)
    np.save(out / "probs.npy", probs)
    print(res)
