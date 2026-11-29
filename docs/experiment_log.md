# Experiment log

Every run writes `results/<run>/meta.json` (config, seed, git commit, hardware, start time). This log
records what ran, where, and what we noticed. Times are local (BST).

## 2026-11-29

**Data.** PCam HDF5 (Kaggle mirror `andrewmvd/metastatic-tissue-classification-patchcamelyon`, same
files as the official release; shapes checked: train 262,144, valid 32,768, test 32,768, each 96x96x3
uint8). Converted with `scripts/prepare_data.py pcam` in about 1 minute.
Kaggle competition counts read with `scripts/kaggle_run.py counts`: 220,025 labelled training patches
(89,117 positive), 57,458 test patches.

**Throughput check (laptop, not reported).** ConvNeXt-T at 192 px, batch 128, bf16: about 390 img/s at the
35 W power state, higher when the laptop boosts (about 88 W observed during the full run). Data loading
from the memory map costs about 0.025 s per batch with no workers, so the GPU is the bottleneck. D4 TTA
evaluation of valid + test is a large share of each run's time. Epochs set to 6 for every config.

**Local notebook** `notebooks/01_local_gpu_pcam.ipynb`, executed with `scripts/execute_notebook.py`
on the RTX 4060 Laptop GPU, commit 8694527. Plan: ConvNeXt-T 192 seed 0, EfficientNet-B2 192 seed 0,
ConvNeXt-T 96 seed 0, ConvNeXt-T 192 no-HED seed 0, ConvNeXt-T 192 seeds 1 and 2, then ensembles,
Grad-CAM analysis and figures.

**Kaggle notebook** `notebooks/02_kaggle_t4x2.ipynb`, pushed as private kernel
`azizulabedinazmi/cancerspot-t4x2` (GPU T4 x2, code dataset `cancerspot-code` at commit 8694527).
Trains ConvNeXt-T 192 on GPU 0 and EfficientNet-B2 192 on GPU 1 at the same time on the competition data
(stratified 10% holdout), then writes a D4-TTA ensemble `submission.csv`.

<!-- results and observations are appended below as runs finish -->
