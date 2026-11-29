"""Every figure in the README and paper (PDF for LaTeX, PNG for GitHub). Okabe-Ito palette.

    python scripts/make_figures.py --data data/pcam [--paper-dir "<paper>/figures"]
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from cancerspot.data import ArraySplit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "figures"
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 120})
LABELS = {
    "pilot_convnext_tiny_192_e6_seed0": "ConvNeXt-T 192 px, 6-epoch pilot",
    "convnext_tiny_192_seed0": "ConvNeXt-T 192 px",
    "convnext_tiny_96_seed0": "ConvNeXt-T 96 px",
    "convnext_tiny_192_nohed_seed0": "ConvNeXt-T 192 px, no HED",
    "effnet_b2_192_seed0": "EfficientNet-B2 192 px",
    "ensemble_convnext3_effnet": "Ensemble (4 models)",
}


def save(fig, name):
    F.mkdir(exist_ok=True)
    fig.savefig(F / f"{name}.pdf")
    fig.savefig(F / f"{name}.png", dpi=200)
    plt.close(fig)
    print("figure", name)


def curves():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, (run, lab) in enumerate(LABELS.items()):
        h = R / run / "history.csv"
        if not h.exists():
            continue
        d = pd.read_csv(h)
        ax[0].plot(d.epoch + 1, d.train_loss, "-o", ms=3, color=OKABE[i], label=lab)
        ax[1].plot(d.epoch + 1, d.val_auc, "-o", ms=3, color=OKABE[i], label=lab)
    ax[0].set(xlabel="epoch", ylabel="training BCE loss")
    ax[1].set(xlabel="epoch", ylabel="validation AUC (EMA, no TTA)")
    ax[1].legend(fontsize=8, frameon=False)
    save(fig, "training_curves")


def roc(y):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for i, (run, lab) in enumerate(LABELS.items()):
        p = R / run / "preds_test_d4.npy"
        if not p.exists():
            continue
        fpr, tpr, _ = roc_curve(y, np.load(p))
        auc = json.loads((R / run / "metrics.json").read_text())
        auc = auc.get("test_d4", auc.get("test"))["auc"]
        ax.plot(fpr, tpr, color=OKABE[i], lw=1.4, label=f"{lab} ({auc:.4f})")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="PCam test, D4 TTA")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ins = ax.inset_axes([0.35, 0.35, 0.35, 0.3])
    for i, run in enumerate(LABELS):
        p = R / run / "preds_test_d4.npy"
        if p.exists():
            fpr, tpr, _ = roc_curve(y, np.load(p))
            ins.plot(fpr, tpr, color=OKABE[i], lw=1)
    ins.set(xlim=(0, 0.2), ylim=(0.7, 1.0))
    ins.tick_params(labelsize=6)
    save(fig, "roc_test")


def gradcam_examples(run="convnext_tiny_192_seed0"):
    p = R / f"gradcam_{run}" / "examples.npz"
    if not p.exists():
        return
    d = np.load(p, allow_pickle=True)
    n = len(d["y"])
    fig, ax = plt.subplots(3, n, figsize=(1.35 * n, 4.4))
    names = {"tp": "TP", "tn": "TN", "fp": "FP", "fn": "FN"}
    for j in range(n):
        img = d["images"][j]
        ax[0, j].imshow(img)
        ax[0, j].set_title(f"{names[str(d['kind'][j])]} p={d['p'][j]:.2f}", fontsize=7)
        ax[1, j].imshow(img)
        ax[1, j].imshow(d["cams"][j], cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        ax[2, j].imshow(img)
        ax[2, j].imshow(d["cams_rand"][j], cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        for a in ax[:, j]:
            a.add_patch(plt.Rectangle((31.5, 31.5), 32, 32, fill=False, ec="#56B4E9", lw=0.9))
            a.set_xticks([]), a.set_yticks([])
    ax[0, 0].set_ylabel("patch", fontsize=8)
    ax[1, 0].set_ylabel("Grad-CAM\n(trained)", fontsize=8)
    ax[2, 0].set_ylabel("Grad-CAM\n(random weights)", fontsize=8)
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    save(fig, "gradcam_examples")


def centre_hist(run="convnext_tiny_192_seed0"):
    d = R / f"gradcam_{run}"
    if not (d / "centre_ratio.npy").exists():
        return
    r, y = np.load(d / "centre_ratio.npy"), np.load(d / "labels.npy")
    fig, ax = plt.subplots(figsize=(4.6, 3))
    bins = np.linspace(0, 1, 41)
    for c, lab, col in ((1, "tumour patches", OKABE[3]), (0, "normal patches", OKABE[0])):
        v = r[(y == c) & ~np.isnan(r)]
        ax.hist(v, bins=bins, alpha=0.6, color=col, label=f"{lab} (mean {v.mean():.2f})")
    ax.axvline(1 / 9, color="k", ls="--", lw=1)
    ax.text(1 / 9 + 0.01, ax.get_ylim()[1] * 0.9, "uniform map = 1/9", fontsize=7)
    ax.set(xlabel="share of Grad-CAM mass in the central 32x32 window", ylabel="patches")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "centre_ratio_hist")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "pcam"))
    ap.add_argument("--paper-dir", default=None)
    a = ap.parse_args()
    y = ArraySplit(a.data, "test").y
    curves()
    roc(y)
    gradcam_examples()
    centre_hist()
    if a.paper_dir:
        dst = Path(a.paper_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for f in F.glob("*.pdf"):
            shutil.copy(f, dst / f.name)
        print("copied PDFs to", dst)
