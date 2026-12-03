"""Occlusion test: does the model use the label window or the context around it?

The PCam label depends only on the central 32x32 pixels. We score the full PCam test split three times:
  full      : unchanged patch
  no_centre : the central 32x32 window is replaced by the patch's mean colour
  centre_only: everything outside the window is replaced by the patch's mean colour
If AUC stays high with no_centre, the model predicts the label from surrounding tissue (tumour regions are
spatially contiguous, so context is informative). If centre_only stays high, the window alone suffices.
Masking also shifts the input distribution, so both numbers are lower bounds on what each region carries.

    python scripts/occlusion_analysis.py --runs convnext_tiny_192_seed0 effnet_b2_192_seed0 --data data/pcam
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from cancerspot.augment import d4_views, eval_transform
from cancerspot.data import ArraySplit
from cancerspot.engine import _amp_dtype, load_checkpoint
from cancerspot.metrics import binary_metrics, bootstrap_ci
from cancerspot.utils import make_run_dir, write_json

ROOT = Path(__file__).resolve().parents[1]


def occlude(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "full":
        return x
    x = x.copy()
    mean = x.reshape(len(x), -1, 3).mean(1).astype(np.uint8)[:, None, None, :]
    if mode == "no_centre":
        x[:, 32:64, 32:64] = mean
    elif mode == "centre_only":
        c = x[:, 32:64, 32:64].copy()
        x[:] = mean
        x[:, 32:64, 32:64] = c
    return x


@torch.no_grad()
def score(model, cfg, x_all, mode, dev, bs=256):
    out = np.empty(len(x_all), dtype=np.float32)
    dtype = _amp_dtype(dev)
    for i in range(0, len(x_all), bs):
        xb = torch.from_numpy(occlude(np.ascontiguousarray(x_all[i : i + bs]), mode)).to(dev)
        x = eval_transform(xb, cfg["img_size"])
        acc = 0
        for v in d4_views(x):
            with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                acc = acc + torch.sigmoid(model(v.contiguous(memory_format=torch.channels_last)).float().squeeze(1))
        out[i : i + bs] = (acc / 8).cpu().numpy()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "pcam"))
    ap.add_argument("--out", default=str(ROOT / "results" / "occlusion"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    te = ArraySplit(a.data, "test")
    out = make_run_dir(Path(a.out).parent, Path(a.out).name)
    res = {"note": "PCam test, D4 TTA, masked region filled with the patch mean colour"}
    for run in a.runs:
        model, cfg = load_checkpoint(ROOT / "checkpoints" / run / "best.pt")
        res[run] = {}
        for mode in ("full", "no_centre", "centre_only"):
            p = score(model, cfg, te.x, mode, dev)
            np.save(out / f"{run}_{mode}.npy", p)
            m = binary_metrics(te.y, p)
            m.update(bootstrap_ci(te.y, p, n_boot=500))
            res[run][mode] = m
            print(run, mode, round(m["auc"], 4), round(m["acc"], 4), flush=True)
    write_json(out / "metrics.json", res)
