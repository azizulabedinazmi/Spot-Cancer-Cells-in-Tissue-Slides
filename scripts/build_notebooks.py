"""Generate the two runnable notebooks from the cell sources below (keeps them diff-friendly).

    python scripts/build_notebooks.py
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


RUN_HELPER = '''import subprocess, sys, os
def run(*args, env=None):
    """Run a repo script with this kernel's Python and stream its output."""
    cmd = [sys.executable, *map(str, args)]
    print(">", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, **(env or {})})
    for line in p.stdout:
        print(line, end="")
    if p.wait() != 0:
        raise RuntimeError(f"failed: {cmd}")'''

LOCAL = [
    ("md", """# Spot Cancer Cells in Tissue Slides: local GPU notebook

Runs the full PatchCamelyon (PCam) benchmark on a single consumer GPU (developed on an
**RTX 4060 Laptop, 8 GB**). Every reported number comes from the scripts called here, and every run
writes its config, seed, commit and hardware to `results/<run>/`.

Steps: environment check, data download and conversion, training (main model, seeds, ablations,
second backbone), ensemble, Grad-CAM analysis, figures and paper numbers.

Approximate cost on the RTX 4060 Laptop is printed per epoch (`img/s`) in each log."""),
    ("code", """from pathlib import Path
REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_RAW, DATA = REPO / "data" / "pcam_raw", REPO / "data" / "pcam"
import torch, timm
print("torch", torch.__version__, "| timm", timm.__version__, "| cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GB")"""),
    ("code", RUN_HELPER),
    ("md", """## 1. Data
PCam HDF5 files (Veeling et al., CC0) from the Kaggle mirror `andrewmvd/metastatic-tissue-classification-patchcamelyon`
(needs `~/.kaggle/kaggle.json`). The official release on Zenodo (record 2546921) works too: put the
`.h5` files (gunzipped) in `data/pcam_raw/`. Conversion writes uncompressed `.npy` memory maps (about 9 GB)."""),
    ("code", """FILES = ["pcam/training_split.h5", "pcam/validation_split.h5", "pcam/test_split.h5",
         "Labels/Labels/camelyonpatch_level_2_split_train_y.h5",
         "Labels/Labels/camelyonpatch_level_2_split_valid_y.h5",
         "Labels/Labels/camelyonpatch_level_2_split_test_y.h5"]
if not (DATA / "test_y.npy").exists():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not list(DATA_RAW.rglob(Path(f).name)):
            subprocess.run(["kaggle", "datasets", "download", "andrewmvd/metastatic-tissue-classification-patchcamelyon",
                            "-f", f, "-p", str(DATA_RAW)], check=True)
    run("scripts/prepare_data.py", "pcam", "--raw", DATA_RAW, "--out", DATA)
import numpy as np
for s in ("train", "valid", "test"):
    y = np.load(DATA / f"{s}_y.npy"); print(s, len(y), "positives:", round(float(y.mean()), 4))"""),
    ("md", "## 2. Smoke test (about 1 minute)"),
    ("code", """run("-m", "pytest", "-q")"""),
    ("md", """## 3. Training runs
**Main model:** ImageNet-22k pretrained ConvNeXt-Tiny, input 96 -> 192 px, AdamW + cosine, EMA weights,
GPU augmentation (D4, rotation, small shift, HED stain jitter, colour jitter), 3 epochs, 3 seeds.
A 6-epoch pilot (`configs/pilot_convnext_tiny_192_e6.yaml`, kept in `results/pilot_*`) peaked on
validation AUC at epoch 2 and then overfit, so every run uses 3 epochs (decided on validation data only).
The checkpoint is selected on **validation** AUC only; the test split is touched once at the end.

**Ablations (seed 0):** no upscaling (96 px), no HED stain jitter. **Second backbone:** EfficientNet-B2
for the ensemble. Order: seed 0 first, then the second backbone and the ablations, then seeds 1 and 2,
so the early results are already usable. Finished runs are skipped, so the cell can resume."""),
    ("code", """PLAN = [("convnext_tiny_192", 0), ("effnet_b2_192", 0), ("convnext_tiny_96", 0),
        ("convnext_tiny_192_nohed", 0), ("convnext_tiny_192", 1), ("convnext_tiny_192", 2)]
for cfg, seed in PLAN:
    if not (REPO / "results" / f"{cfg}_seed{seed}" / "metrics.json").exists():
        run("scripts/train.py", "--config", f"configs/{cfg}.yaml", "--data", DATA, "--seed", seed)"""),
    ("md", "## 4. Results of each run"),
    ("code", """import json, pandas as pd
rows = []
for cfg, seed in PLAN:
    m = json.load(open(REPO / "results" / f"{cfg}_seed{seed}" / "metrics.json"))
    rows.append({"run": f"{cfg}_seed{seed}", "epoch": m["selected_epoch"], "hours": round(m["train_hours"], 2),
                 "val_auc_d4": m["valid_d4"]["auc"], "test_auc": m["test_none"]["auc"],
                 "test_auc_d4": m["test_d4"]["auc"], "test_acc_d4": m["test_d4"]["acc"]})
pd.DataFrame(rows).round(4)"""),
    ("md", "## 5. Ensembles (average of D4-TTA probabilities)"),
    ("code", """ens = {"ensemble_convnext3": ["convnext_tiny_192_seed0", "convnext_tiny_192_seed1", "convnext_tiny_192_seed2"],
       "ensemble_convnext3_effnet": ["convnext_tiny_192_seed0", "convnext_tiny_192_seed1", "convnext_tiny_192_seed2",
                                     "effnet_b2_192_seed0"]}
for name, members in ens.items():
    if not (REPO / "results" / name).exists():
        run("scripts/ensemble.py", "--runs", *[f"results/{m}" for m in members], "--data", DATA, "--tta", "d4",
            "--out", f"results/{name}")"""),
    ("md", """## 6. Grad-CAM: where does the model look?
Centre-mass ratio (share of the map inside the label-defining 32x32 centre; uniform = 0.111) and the
model-randomisation sanity check, on 2,000 class-balanced test patches."""),
    ("code", """for r in ("convnext_tiny_192_seed0", "effnet_b2_192_seed0"):
    if not (REPO / "results" / f"gradcam_{r}").exists():
        run("scripts/gradcam_analysis.py", "--ckpt", f"checkpoints/{r}/best.pt", "--data", DATA, "--out", f"results/gradcam_{r}")"""),
    ("md", "## 7. Figures, tables and paper numbers"),
    ("code", """run("scripts/make_figures.py", "--data", DATA)
run("scripts/make_paper_numbers.py")
from IPython.display import Image, display
for f in ("gradcam_examples.png", "training_curves.png", "roc_test.png"):
    p = REPO / "figures" / f
    if p.exists(): display(Image(filename=str(p)))"""),
]

KAGGLE = [
    ("md", """# Spot Cancer Cells in Tissue Slides: Kaggle GPU T4 x2 notebook

Trains **two backbones at the same time, one per T4** (no DDP needed), ensembles them with D4
test-time augmentation and writes `submission.csv` for the Histopathologic Cancer Detection
competition (late submission). Set `DATA_SOURCE = "pcam"` to run the PCam benchmark instead.

Inputs to attach: the competition data, `azizulabedinazmi/cancerspot-code` (this repo as a tarball;
or turn on Internet and the cell below clones GitHub), and for PCam mode
`andrewmvd/metastatic-tissue-classification-patchcamelyon`. Accelerator: **GPU T4 x2**, Internet on
(timm downloads ImageNet weights)."""),
    ("code", """DATA_SOURCE = "kaggle"          # "kaggle" (competition) or "pcam" (benchmark)
MODELS = ["convnext_tiny_192", "effnet_b2_192"]   # one per GPU
SEED = 0
import os, subprocess, sys, tarfile, glob
from pathlib import Path
REPO = Path("/kaggle/working/cancerspot")
if not REPO.exists():
    # Kaggle unpacks archives in datasets, so look for the unpacked tree first, then the tarball
    inits = glob.glob("/kaggle/input/**/src/cancerspot/__init__.py", recursive=True)
    tars = glob.glob("/kaggle/input/**/cancerspot_code.tar", recursive=True)
    if inits:
        import shutil
        shutil.copytree(Path(inits[0]).parents[2], REPO)
    elif tars:
        REPO.mkdir(parents=True); tarfile.open(tars[0]).extractall(REPO)
    else:
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/azizulabedinazmi/Spot-Cancer-Cells-in-Tissue-Slides.git", str(REPO)], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO), "--no-deps"], check=True)
sys.path.insert(0, str(REPO / "src"))  # the running kernel does not see a fresh editable install
commit_file = REPO / "COMMIT"
if commit_file.exists():
    os.environ["CANCERSPOT_COMMIT"] = commit_file.read_text().strip()
import torch, timm
print("torch", torch.__version__, "timm", timm.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"""),
    ("code", RUN_HELPER),
    ("md", "## 1. Convert data to memory-mapped arrays (local VM disk)"),
    ("code", """if DATA_SOURCE == "kaggle":
    RAW = Path(glob.glob("/kaggle/input/**/train_labels.csv", recursive=True)[0]).parent
    DATA = Path("/tmp/hcd")
    run("scripts/prepare_data.py", "kaggle", "--raw", RAW, "--out", DATA, "--workers", os.cpu_count())
else:
    RAW = Path(glob.glob("/kaggle/input/**/pcam", recursive=True)[0]).parent
    DATA = Path("/tmp/pcam")
    run("scripts/prepare_data.py", "pcam", "--raw", RAW, "--out", DATA)
!ls -la {DATA}"""),
    ("md", "## 2. Train both models in parallel, one per GPU"),
    ("code", """procs = []
n_gpu = torch.cuda.device_count()
for i, m in enumerate(MODELS):
    log = open(f"/kaggle/working/train_{m}.log", "w")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i % max(n_gpu, 1))}
    cmd = [sys.executable, "scripts/train.py", "--config", f"configs/{m}.yaml", "--data", str(DATA),
           "--seed", str(SEED), "--results", "/kaggle/working/results", "--checkpoints", "/kaggle/working/checkpoints",
           "--set", "workers=2", "max_wall_hours=10"]
    procs.append((m, subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env), log))
    if n_gpu < 2:
        procs[-1][1].wait()
import time
while any(p.poll() is None for _, p, _ in procs):
    time.sleep(120)
    for m, _, _ in procs:
        lines = [l for l in open(f"/kaggle/working/train_{m}.log") if "epoch" in l or "step" in l]
        print(m, "|", lines[-1].strip() if lines else "starting")
for m, p, log in procs:
    log.close(); print(m, "exit code", p.returncode)
    print(open(f"/kaggle/working/train_{m}.log").read()[-1500:])"""),
    ("md", "## 3. Ensemble with D4 TTA and write the submission"),
    ("code", """runs = [f"/kaggle/working/results/{m}_seed{SEED}" for m in MODELS]
args = ["scripts/ensemble.py", "--runs", *runs, "--data", DATA, "--tta", "d4", "--out", "/kaggle/working/results/ensemble"]
if DATA_SOURCE == "kaggle":
    args += ["--submission", "/kaggle/working/submission.csv"]
run(*args)
import json
for r in runs + ["/kaggle/working/results/ensemble"]:
    m = json.load(open(f"{r}/metrics.json"))
    print(Path(r).name, {k: round(v["auc"], 5) for k, v in m.items() if isinstance(v, dict) and "auc" in v})"""),
    ("md", "## 4. Grad-CAM preview (PCam mode reports the centre-mass ratio on labelled test patches)"),
    ("code", """import numpy as np, matplotlib.pyplot as plt
from cancerspot.engine import load_checkpoint
from cancerspot.gradcam import gradcam
model, cfg = load_checkpoint(f"/kaggle/working/checkpoints/{MODELS[0]}_seed{SEED}/best.pt")
x = np.load(DATA / "valid_x.npy", mmap_mode="r"); y = np.load(DATA / "valid_y.npy")
idx = np.concatenate([np.flatnonzero(y == 1)[:6], np.flatnonzero(y == 0)[:6]])
cams, p = gradcam(model, torch.from_numpy(np.ascontiguousarray(x[idx])), cfg["img_size"], torch.device("cuda"))
fig, ax = plt.subplots(2, 12, figsize=(24, 4.4))
for j in range(12):
    ax[0, j].imshow(x[idx[j]]); ax[0, j].set_title(f"y={y[idx[j]]} p={p[j]:.2f}", fontsize=9)
    ax[1, j].imshow(x[idx[j]]); ax[1, j].imshow(cams[j], cmap="jet", alpha=0.45)
    for a in ax[:, j]:
        a.add_patch(plt.Rectangle((32, 32), 32, 32, fill=False, ec="w", lw=1)); a.axis("off")
plt.tight_layout(); plt.savefig("/kaggle/working/gradcam_preview.png", dpi=110); plt.show()
if DATA_SOURCE == "pcam":
    run("scripts/gradcam_analysis.py", "--ckpt", f"/kaggle/working/checkpoints/{MODELS[0]}_seed{SEED}/best.pt",
        "--data", DATA, "--out", f"/kaggle/working/results/gradcam_{MODELS[0]}_seed{SEED}")"""),
    ("code", """# keep the output small: drop 'last' checkpoints
!rm -f /kaggle/working/checkpoints/*/last.pt
!du -sh /kaggle/working/*"""),
]

if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    nbf.write(nb(LOCAL), out / "01_local_gpu_pcam.ipynb")
    nbf.write(nb(KAGGLE), out / "02_kaggle_t4x2.ipynb")
    print("wrote notebooks/01_local_gpu_pcam.ipynb and notebooks/02_kaggle_t4x2.ipynb")
