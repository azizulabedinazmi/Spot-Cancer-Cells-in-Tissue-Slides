"""Extra analyses asked for by the simulated review (docs/review/), computed from saved predictions only.

Needs results/ (occlusion, Grad-CAM and per-run predictions) and the PCam label arrays
data/pcam/{valid,test}_y.npy; no images or checkpoints. Writes results/review/metrics.json.

    python scripts/review_analysis.py
"""

import json
from pathlib import Path

import numpy as np

from cancerspot.metrics import fast_auc

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RUNS = {"Cnx": "convnext_tiny_192_seed0", "Eff": "effnet_b2_192_seed0"}
N_BOOT = 1000


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def occlusion_drops(y):
    """Window-hidden AUC drop per model and the difference between models, on the same resamples."""
    p = {k: {m: np.load(R / "occlusion" / f"{run}_{m}.npy") for m in ("full", "no_centre")} for k, run in RUNS.items()}
    drop = {k: fast_auc(y, p[k]["full"]) - fast_auc(y, p[k]["no_centre"]) for k in RUNS}
    rng = np.random.default_rng(0)
    bs = {k: np.empty(N_BOOT) for k in RUNS}
    for b in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        for k in RUNS:
            bs[k][b] = fast_auc(y[i], p[k]["full"][i]) - fast_auc(y[i], p[k]["no_centre"][i])
    diff = bs["Cnx"] - bs["Eff"]
    out = {k: {"drop": float(drop[k]), "ci": ci(bs[k])} for k in RUNS}
    out["diff_Cnx_minus_Eff"] = {"diff": float(drop["Cnx"] - drop["Eff"]), "ci": ci(diff), "p_le_0": float((diff <= 0).mean())}
    # per-patch flips of the 0.5 decision when the window is hidden
    for k in RUNS:
        a, h = p[k]["full"] >= 0.5, p[k]["no_centre"] >= 0.5
        out[k]["flip_all"] = float((a != h).mean())
        out[k]["flip_pos"] = float((a != h)[y == 1].mean())
        out[k]["flip_neg"] = float((a != h)[y == 0].mean())
        out[k]["neg_to_pos"] = float((~a & h)[y == 0].mean())
    return out


def gradcam(_):
    """Centre-mass ratio against each architecture's own random-weight value; maps with no mass; paired gap."""
    out = {}
    g = {}
    for k, run in RUNS.items():
        d = R / f"gradcam_{run}"
        m = json.loads((d / "metrics.json").read_text())
        r, yy, pp = np.load(d / "centre_ratio.npy"), np.load(d / "labels.npy"), np.load(d / "probs.npy")
        g[k] = (r, yy, pp)
        tp = (yy == 1) & (pp >= 0.5) & np.isfinite(r)
        rand = m["centre_ratio_random_weights"]["mean"]
        out[k] = {"n": int(len(r)), "n_empty": int((~np.isfinite(r)).sum()),
                  "n_empty_tn": int((~np.isfinite(r) & (yy == 0) & (pp < 0.5)).sum()),
                  "tp_mean": float(r[tp].mean()), "rand_mean": float(rand), "tp_minus_rand": float(r[tp].mean() - rand),
                  "tp_above_rand": float((r[tp] > rand).mean())}
    # same patches in both runs (same sampling seed): compare ratios on patches that are true positives for both
    (rc, yc, pc), (re, ye, pe) = g["Cnx"], g["Eff"]
    assert np.array_equal(yc, ye), "Grad-CAM runs used different patches"
    both = (yc == 1) & (pc >= 0.5) & (pe >= 0.5) & np.isfinite(rc) & np.isfinite(re)
    d = re[both] - rc[both]
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    out["paired_tp"] = {"n": int(both.sum()), "cnx": float(rc[both].mean()), "eff": float(re[both].mean()),
                        "diff_Eff_minus_Cnx": float(d.mean()), "ci": ci(bs)}
    return out


def youden(y, p):
    t = np.unique(np.quantile(p, np.linspace(0.001, 0.999, 999)))
    j = [((p >= s)[y == 1].mean() + (p < s)[y == 0].mean()) for s in t]
    return float(t[int(np.argmax(j))])


def thresholds(yv, yt):
    """Threshold chosen on validation (Youden's J) and test sensitivity/specificity at 0.5 and at that threshold."""
    out = {}
    runs = [f"convnext_tiny_192_seed{s}" for s in range(3)] + ["effnet_b2_192_seed0"]
    for run in runs:
        pv, pt = np.load(R / run / "preds_valid_d4.npy"), np.load(R / run / "preds_test_d4.npy")
        t = youden(yv, pv)
        out[run] = {"t": t}
        for name, s in (("half", 0.5), ("val", t)):
            out[run][f"sens_{name}"] = float((pt >= s)[yt == 1].mean())
            out[run][f"spec_{name}"] = float((pt < s)[yt == 0].mean())
            out[run][f"acc_{name}"] = float(((pt >= s) == (yt == 1)).mean())
            out[run][f"val_sens_{name}"] = float((pv >= s)[yv == 1].mean())
    cn = [out[f"convnext_tiny_192_seed{s}"] for s in range(3)]
    out["convnext_mean"] = {k: float(np.mean([c[k] for c in cn])) for k in cn[0]}
    return out


if __name__ == "__main__":
    yv = np.load(ROOT / "data" / "pcam" / "valid_y.npy").astype(int).ravel()
    yt = np.load(ROOT / "data" / "pcam" / "test_y.npy").astype(int).ravel()
    res = {"note": "computed from saved predictions; see docs/review/editorial_decision.md",
           "occlusion": occlusion_drops(yt), "gradcam": gradcam(yt), "threshold": thresholds(yv, yt)}
    (R / "review").mkdir(exist_ok=True)
    (R / "review" / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
