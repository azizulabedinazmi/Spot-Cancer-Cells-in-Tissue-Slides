"""Where the Kaggle competition test images come from, and a clean comparison on them.

Exact byte hashes match each competition test image to PCam train/valid/test. PCam-trained models chose their
checkpoint on PCam valid, so the only subset untouched by any selection is the part that comes from PCam test.
On that subset we score every model with the public PCam test labels (analysis only, never used for training
or selection) and compare Kaggle-trained with PCam-trained models.

    python scripts/overlap_check.py   ->  results/kaggle/overlap.json
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from cancerspot.metrics import bootstrap_ci, fast_auc, paired_bootstrap_auc_diff

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "results" / "kaggle"
KG = K / "cancerspot-t4x2" / "results"
PM = K / "pcam_models"


def hashes(path):
    x = np.load(path, mmap_mode="r")
    return [hashlib.sha1(np.ascontiguousarray(x[i]).tobytes()).hexdigest() for i in range(len(x))]


if __name__ == "__main__":
    kt = hashes(ROOT / "data" / "hcd_test" / "test_x.npy")
    pos = {h: i for i, h in enumerate(kt)}
    out = {"kaggle_test_n": len(kt), "kaggle_test_unique": len(pos)}
    sub = {}
    for split in ("train", "valid", "test"):
        h = hashes(ROOT / "data" / "pcam" / f"{split}_x.npy")
        y = np.load(ROOT / "data" / "pcam" / f"{split}_y.npy").astype(int).ravel()
        idx = [(pos[v], y[j]) for j, v in enumerate(h) if v in pos]
        out[f"pcam_{split}_n"] = len(h)
        out[f"pcam_{split}_in_kaggle_test"] = len({i for i, _ in idx})
        if idx:
            k = dict(idx)  # first label per Kaggle index
            sub[split] = (np.array(sorted(k)), np.array([k[i] for i in sorted(k)]))

    models = {
        "KgConvnext": KG / "convnext_tiny_192_seed0" / "preds_test_d4.npy",
        "KgEffnet": KG / "effnet_b2_192_seed0" / "preds_test_d4.npy",
        "PcConvnext0": PM / "convnext_tiny_192_seed0_kaggletest_d4.npy",
        "PcConvnext1": PM / "convnext_tiny_192_seed1_kaggletest_d4.npy",
        "PcConvnext2": PM / "convnext_tiny_192_seed2_kaggletest_d4.npy",
        "PcEffnet": PM / "effnet_b2_192_seed0_kaggletest_d4.npy",
    }
    P = {k: np.load(v) for k, v in models.items() if v.exists()}
    if {"KgConvnext", "KgEffnet"} <= P.keys():
        P["TwoModel"] = (P["KgConvnext"] + P["KgEffnet"]) / 2
    pc = [k for k in ("PcConvnext0", "PcConvnext1", "PcConvnext2", "PcEffnet") if k in P]
    if len(pc) == 4:
        P["PcamFour"] = np.mean([P[k] for k in pc], axis=0)
        if "TwoModel" in P:
            P["AllSix"] = np.mean([P[k] for k in pc] + [P["KgConvnext"], P["KgEffnet"]], axis=0)

    res = {}
    for split, (i, y) in sub.items():
        res[split] = {"n": int(len(i)), "pos": int(y.sum())}
        for name, p in P.items():
            res[split][name] = {"auc": fast_auc(y, p[i]), **bootstrap_ci(y, p[i])}
        if {"KgConvnext", "PcConvnext0"} <= P.keys():
            res[split]["diff_PcConvnext0_vs_KgConvnext"] = paired_bootstrap_auc_diff(y, P["PcConvnext0"][i], P["KgConvnext"][i])
        if {"KgEffnet", "PcEffnet"} <= P.keys():
            res[split]["diff_PcEffnet_vs_KgEffnet"] = paired_bootstrap_auc_diff(y, P["PcEffnet"][i], P["KgEffnet"][i])
        if {"TwoModel", "PcamFour"} <= P.keys():
            res[split]["diff_PcamFour_vs_TwoModel"] = paired_bootstrap_auc_diff(y, P["PcamFour"][i], P["TwoModel"][i])
    out["subsets"] = res
    (K / "overlap.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "subsets"}, indent=2))
    for split, r in res.items():
        print(split, r["n"], {k: round(v["auc"], 4) if "auc" in v else v for k, v in r.items() if isinstance(v, dict)})
