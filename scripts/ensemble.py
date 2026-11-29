"""Average saved predictions of several runs and score them (or write a Kaggle submission).

    python scripts/ensemble.py --runs results/a results/b --data data/pcam --tta d4 --out results/ensemble_ab
    python scripts/ensemble.py --runs ... --data /tmp/hcd --tta d4 --out results/ens --submission submission.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cancerspot.data import ArraySplit
from cancerspot.metrics import binary_metrics, bootstrap_ci, paired_bootstrap_auc_diff
from cancerspot.utils import make_run_dir, write_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tta", default="d4", choices=["none", "d4"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--submission", default=None)
    a = ap.parse_args()

    out = make_run_dir(Path(a.out).parent, Path(a.out).name)
    res = {"runs": a.runs, "tta": a.tta}
    for split in ("valid", "test"):
        preds = [np.load(Path(r) / f"preds_{split}_{a.tta}.npy") for r in a.runs]
        p = np.mean(preds, axis=0).astype(np.float32)
        np.save(out / f"preds_{split}_{a.tta}.npy", p)
        sp = ArraySplit(a.data, split)
        if sp.y is not None:
            res[split] = binary_metrics(sp.y, p)
            if split == "test":
                res[split].update(bootstrap_ci(sp.y, p))
                res["test_vs_members"] = {r: paired_bootstrap_auc_diff(sp.y, p, q) for r, q in zip(a.runs, preds)}
        if split == "test" and a.submission:
            ids = pd.read_csv(Path(a.data) / "test_ids.csv")["id"]
            pd.DataFrame({"id": ids, "label": p}).to_csv(a.submission, index=False)
            print("wrote", a.submission)
    write_json(out / "metrics.json", res)
    print({k: (v["auc"] if isinstance(v, dict) and "auc" in v else v) for k, v in res.items() if k != "test_vs_members"})
