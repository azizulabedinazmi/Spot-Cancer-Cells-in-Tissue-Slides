"""Apply PCam-trained checkpoints to the Kaggle competition test set and write submissions.

No competition label and no PCam test label is used: the models were trained on PCam train and selected on
PCam valid (slide-disjoint). Predictions are saved per run so ensembles can be rebuilt without a GPU.

    python scripts/predict_kaggle.py --raw data/hcd_raw --runs convnext_tiny_192_seed0 effnet_b2_192_seed0 \
        --out results/kaggle/pcam_models --submission results/kaggle/pcam_models/submission_x.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cancerspot.data import ArraySplit, _fill_from_tifs
from cancerspot.engine import load_checkpoint, predict

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder with test/*.tif and sample_submission.csv")
    ap.add_argument("--runs", nargs="+", required=True, help="run names with checkpoints/<run>/best.pt")
    ap.add_argument("--out", default=str(ROOT / "results" / "kaggle" / "pcam_models"))
    ap.add_argument("--extra-preds", nargs="*", default=[], help="other .npy prediction files in sample_submission order")
    ap.add_argument("--submission", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(raw / "sample_submission.csv")["id"]
    arr_dir = ROOT / "data" / "hcd_test"
    arr_dir.mkdir(parents=True, exist_ok=True)
    if not (arr_dir / "test_x.npy").exists():
        _fill_from_tifs([str(raw / "test" / f"{i}.tif") for i in ids], arr_dir / "test_x.npy", a.workers)
    split = ArraySplit(arr_dir, "test")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preds = []
    for run in a.runs:
        f = out / f"{run}_kaggletest_d4.npy"
        if not f.exists():
            model, cfg = load_checkpoint(ROOT / "checkpoints" / run / "best.pt")
            p = predict(model, split, cfg["img_size"], 256, dev, tta="d4", workers=0)
            np.save(f, p)
            print("predicted", run, flush=True)
        preds.append(np.load(f))
    preds += [np.load(p) for p in a.extra_preds]
    if a.submission:
        p = np.mean(preds, axis=0)
        pd.DataFrame({"id": ids, "label": p}).to_csv(a.submission, index=False)
        print("wrote", a.submission, "from", len(preds), "models")
