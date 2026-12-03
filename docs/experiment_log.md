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

### 18:10-19:25 pilot, ConvNeXt-T 192 px, 6 epochs (local, commit 8694527)
`results/pilot_convnext_tiny_192_e6_seed0`. Validation AUC per epoch 0.9722, 0.9722, 0.9706, 0.9660,
0.9618, 0.9598; training loss kept falling. Best epoch 2. Test AUC 0.9702
(no TTA), 0.9722 (D4 TTA). 1.22 h. **Decision (validation only): all runs use 3 epochs, warm-up 0.3.**
The notebook was stopped after this run (the next run had only started) and restarted at commit 610ee98.
The aborted partial EfficientNet folder was moved to `data/aborted/` (not reported).

### Kaggle T4 x2 (kernel version run by the author after cancelling v2; code dataset at commit e6d2d9c)
Competition data, random stratified 10% holdout, 6-epoch configs (launched before the pilot decision).
Holdout AUC kept rising to the last epoch (ConvNeXt 0.9971, EffNet 0.9975 with TTA; ensemble 0.9976), because a random
holdout shares slides with training, so selection picked the most overfit epoch. Late-submission scores
(`results/kaggle/submissions.json`, via `scripts/kaggle_run.py submit`):

| submission | private | public |
|---|---|---|
| ConvNeXt-T 192 only | 0.9690 | 0.9706 |
| EfficientNet-B2 192 only | 0.9655 | 0.9690 |
| ensemble of the two | 0.9715 | 0.9727 |

The Grad-CAM preview cell failed (`ModuleNotFoundError: cancerspot.engine`: a fresh editable install is not
visible in the running kernel); fixed by adding `src` to `sys.path` in the notebook.

### 19:30 restart, 3-epoch protocol (local, commit 610ee98)
ConvNeXt-T 192 seed 0: best epoch 2 (val 0.9714), test AUC 0.9704 / 0.9727 (TTA), 95% CI
[0.9712, 0.9742], accuracy 88.9% at 0.5. 0.62 h. Higher AUC than the pilot in half the time.

### Rest of the local notebook (3-epoch protocol, commit 610ee98)
All numbers on PCam test, D4 TTA / no TTA (`results/<run>/metrics.json`):

| run | test AUC (TTA) | no TTA |
|---|---|---|
| ConvNeXt-T 192 seed 1 | 0.9702 | 0.9671 |
| ConvNeXt-T 192 seed 2 | 0.9772 | 0.9754 |
| ConvNeXt-T 96 px | 0.9673 | 0.9632 |
| ConvNeXt-T 192 no HED | 0.9760 | 0.9735 |
| EfficientNet-B2 192 | 0.9683 | 0.9665 |
| ensemble 3 x ConvNeXt | 0.9769 | - |
| ensemble 3 x ConvNeXt + EffNet | 0.9770 | - |

No-HED has higher test AUC than seed 0 but lower validation AUC with TTA (0.9712 vs 0.9740); the seed range (0.0070)
is larger than this gap, so we do not claim HED jitter hurts or helps.

### Occlusion probe (`scripts/occlusion_analysis.py`, mean-colour fill)
ConvNeXt-T seed 0: full 0.9727, window hidden 0.9567, only window 0.8310. EfficientNet-B2: 0.9683, 0.9623, 0.7952.
Grad-CAM centre-mass ratio on true positives: ConvNeXt 0.131, EfficientNet 0.187 (uniform 0.111);
randomisation Spearman -0.001 and -0.016 (both pass).

### Kaggle re-score with PCam-trained models (2026-12-03)
`scripts/predict_kaggle.py` applied the four PCam models to the competition test set. Before scoring, the final
submission was fixed as the six-model mean (4 PCam + 2 Kaggle); the PCam-only ensemble is reported next to it.
Late submissions: PCam-4 0.9788 private / 0.9773 public; all six 0.9785 / 0.9769.

`scripts/overlap_check.py` (exact SHA-1 of the uint8 arrays): competition test = 28,108 PCam valid + 29,350 PCam
test images, 0 PCam train. Scoring locally with PCam labels reproduces every leaderboard score within 0.0001
(valid part = public, test part = private). PCam-selected models saw PCam valid labels during epoch selection,
so only the private part is a clean comparison: PCam-4 minus Kaggle pair +0.0073 [0.0064, 0.0082].
