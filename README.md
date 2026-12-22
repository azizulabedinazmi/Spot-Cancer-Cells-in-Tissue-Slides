<p align="center">
  <img src="assets/banner.svg" width="100%" alt="Animated banner: H and E tissue cells drift while a scanner line sweeps and a Grad-CAM glow pulses over a tumour cluster inside the 32 pixel label window"/>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&duration=3500&pause=800&color=38BDF8&center=true&vCenter=true&width=760&lines=Is+there+tumour+in+the+centre+of+this+patch%3F;ConvNeXt+%2B+EfficientNet+on+327%2C680+PCam+patches;Grad-CAM+scored+against+the+32x32+label+window;Runs+on+a+laptop+RTX+4060+and+Kaggle+T4+x2" alt="Typing tagline"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="assets/badges/license.svg" alt="MIT licence"/></a>
  <a href="https://www.python.org/"><img src="assets/badges/python.svg" alt="Python 3.10+"/></a>
  <a href="https://pytorch.org/"><img src="assets/badges/pytorch.svg" alt="PyTorch 2.x"/></a>
  <a href="https://github.com/huggingface/pytorch-image-models"><img src="assets/badges/timm.svg" alt="timm 1.0"/></a>
  <a href="tests/"><img src="assets/badges/tests.svg" alt="Tests: pytest and ruff"/></a>
  <a href="https://docs.astral.sh/ruff/"><img src="assets/badges/ruff.svg" alt="Code style: ruff"/></a>
  <a href="notebooks/02_kaggle_t4x2.ipynb"><img src="assets/badges/kaggle.svg" alt="Kaggle T4 x2"/></a>
  <a href="https://orcid.org/0009-0003-5269-6900"><img src="assets/badges/orcid.svg" alt="ORCID 0009-0003-5269-6900"/></a>
</p>

## TL;DR

PatchCamelyon (PCam) has 327,680 lymph-node patches of 96x96 px. A patch is "tumour" only if its **central
32x32 px** contains tumour. We fine-tune ImageNet ConvNeXt-Tiny and EfficientNet-B2 with all augmentation
on the GPU, on one laptop RTX 4060 and on free Kaggle T4 x2. Because the label lives in the centre, Grad-CAM
explanations can be **measured**, not just looked at: we score how much of each heat map lands in the label
window and run the model-randomisation sanity check. Every number below is generated from `results/`.

**What we found**

- ConvNeXt-T reaches **0.9734 +/- 0.0036** test AUC over 3 seeds (8-view TTA); a 4-model ensemble reaches **0.9770**.
- Hiding the label window costs ConvNeXt-T only 0.016 AUC (0.9727 to 0.9567); showing *only* the window drops
  it to 0.8310. The surrounding tissue is enough to predict the centre label almost as well as the full
  patch (sufficiency; the probe cannot say how much the model uses the centre when it is visible).
- Grad-CAM and occlusion disagree: on the same true positives EfficientNet-B2 maps put 0.187 of their mass in
  the window against 0.135 for ConvNeXt, yet hiding the window costs EfficientNet less AUC (0.0060 vs 0.0161).
  One seed per model, so treat the ordering as suggestive. Check heat maps with an intervention, not by eye.
- The Kaggle competition test set is PCam validation + PCam test (exact hashes: 28,108 + 29,350 images). On
  the PCam-test part (the private leaderboard), our PCam pipeline beats our Kaggle pipeline by +0.0073 AUC;
  the pipelines differ in selection split, schedule, data and ensemble size. Final pre-committed late
  submission: **0.9785 private / 0.9769 public**.
- A simulated five-reviewer critique of the paper and the revisions it led to are in [`docs/review/`](docs/review/).

<p align="center">
  <img src="assets/results.svg" width="100%" alt="Animated bar chart: PCam test AUC of each model with eight-view test-time augmentation, and ConvNeXt-T test AUC with the label window hidden or shown alone"/>
</p>

## Results (PCam official test split, 32,768 patches)

<!-- RESULTS:START -->
| Model | AUC (no TTA) | AUC (D4 TTA) | Acc. (%) | NLL |
|---|---|---|---|---|
| ConvNeXt-T 192 px (3 seeds, mean) | 0.9710 | 0.9734 +/- 0.0036 | 89.28 | 0.302 |
| EfficientNet-B2 192 px | 0.9665 | 0.9683 | 85.86 | 0.394 |
| Ensemble: 3 x ConvNeXt-T | - | 0.9769 | 89.41 | 0.279 |
| Ensemble: 3 x ConvNeXt-T + EffNet-B2 | - | 0.9770 | 88.75 | 0.292 |
<!-- RESULTS:END -->

AUC with and without eight-view dihedral test-time augmentation (TTA); accuracy and NLL with TTA. Reference:
the PCam repository lists AUC 0.963 / accuracy 89.8% for the P4M-DenseNet of Veeling et al. (2018).
Bootstrap intervals and ablations are in the paper and in
[`results/generated/numbers.tex`](results/generated/numbers.tex).

### Kaggle Histopathologic Cancer Detection (late submissions, AUC)

| Submission | Private | Public |
|---|---|---|
| Kaggle-trained ConvNeXt-T (random holdout, 6 epochs) | 0.9690 | 0.9706 |
| Kaggle-trained EfficientNet-B2 | 0.9655 | 0.9690 |
| Kaggle-trained pair | 0.9715 | 0.9727 |
| PCam-trained 3 x ConvNeXt-T + EfficientNet-B2 | 0.9788 | 0.9773 |
| All six models (fixed as final before scoring) | 0.9785 | 0.9769 |

The PCam-trained models chose their epoch on PCam validation, which is the public-leaderboard part, so their
public scores are not clean; the private part was untouched by any selection
([`results/kaggle/overlap.json`](results/kaggle/overlap.json), `scripts/overlap_check.py`).

## Where does the model look?

<p align="center">
  <img src="assets/gradcam.gif" width="85%" alt="Grad-CAM heat maps fading in and out over PCam test patches; the blue square is the 32 by 32 label window"/>
</p>

<p align="center">
  <img src="figures/gradcam_examples.png" width="100%" alt="Grid of test patches with Grad-CAM from the trained model and from the same network with random weights"/>
</p>

The blue square is the label window. For a faithful explanation of a tumour call, the heat should sit there.
A uniform map puts 1/9 = 0.111 of its mass in that window. Bottom row: the same network with random weights,
which should give unrelated maps (Adebayo et al., 2018).

## Method

<p align="center">
  <img src="assets/pipeline.svg" width="100%" alt="Animated pipeline: patch, GPU augmentation, upscale, backbone with TTA, Grad-CAM check"/>
</p>

```mermaid
flowchart LR
    A[PCam HDF5<br/>96x96 uint8] -->|prepare_data.py| B[(memory-mapped .npy)]
    B -->|random batch| C[GPU augment<br/>D4, rotation, shift,<br/>HED + colour jitter]
    C --> D[x2 upscale<br/>192 px]
    D --> E[ConvNeXt-T / EfficientNet-B2<br/>ImageNet pretrained, EMA]
    E -->|best val AUC| F[D4 TTA x8]
    F --> G[Ensemble]
    E --> H[Grad-CAM]
    H --> I[centre-mass ratio<br/>vs label window]
    H --> J[randomisation<br/>sanity check]
```

| Choice | Why |
|---|---|
| Upscale 96 to 192 px | small patches lose detail through stride-32 backbones; the label window becomes the central 2x2 feature cells |
| GPU augmentation from a memory map | a CPU pipeline is the bottleneck for 96 px patches on a laptop |
| D4 augmentation and 8-view TTA | tissue has no orientation; all 8 rotations/reflections keep the label |
| HED stain jitter | stain colour varies between labs and scanners (Tellez et al., 2019) |
| EMA weights, checkpoint by validation AUC | stable selection without touching the test split |
| Grad-CAM centre-mass ratio | PCam's label rule tells us where the evidence must be |

## Two notebooks

| Notebook | Hardware | What it does |
|---|---|---|
| [`notebooks/01_local_gpu_pcam.ipynb`](notebooks/01_local_gpu_pcam.ipynb) | 1 x RTX 4060 Laptop (8 GB) | PCam benchmark: data, smoke test, 6 training runs, ensembles, Grad-CAM analysis, figures, paper numbers |
| [`notebooks/02_kaggle_t4x2.ipynb`](notebooks/02_kaggle_t4x2.ipynb) | Kaggle GPU T4 x2 | trains two backbones at once (one per GPU), D4-TTA ensemble, `submission.csv` for the competition; `DATA_SOURCE="pcam"` runs the benchmark instead |

Both notebooks call the same scripts, so local and Kaggle runs use identical code.

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

```powershell
kaggle datasets download andrewmvd/metastatic-tissue-classification-patchcamelyon -p data/pcam_raw --unzip
.venv\Scripts\python scripts/prepare_data.py pcam --raw data/pcam_raw --out data/pcam
.venv\Scripts\python scripts/train.py --config configs/convnext_tiny_192.yaml --data data/pcam --seed 0
```

Pick the CUDA wheel that matches your driver (see pytorch.org). The official PCam files from
[Zenodo](https://zenodo.org/record/2546921) work too: gunzip them into `data/pcam_raw/`.

<details>
<summary><b>Repository structure</b></summary>

| Path | Contents |
|---|---|
| `src/cancerspot/` | `data` (conversion, memory-mapped batches), `augment` (GPU D4, affine, HED, colour), `model` (timm factory, EMA), `engine` (train, predict, TTA), `metrics` (AUC, bootstrap), `gradcam` (Grad-CAM, centre ratio, randomisation check), `utils` (seed, run metadata) |
| `scripts/` | `prepare_data.py`, `train.py`, `ensemble.py`, `gradcam_analysis.py`, `make_figures.py`, `make_paper_numbers.py`, `make_readme_assets.py`, `kaggle_run.py`, `predict_kaggle.py`, `occlusion_analysis.py`, `overlap_check.py`, `build_notebooks.py`, `execute_notebook.py` |
| `configs/` | one YAML per experiment; `base.yaml` holds the shared defaults |
| `notebooks/` | the two runnable notebooks (generated by `scripts/build_notebooks.py`) |
| `results/` | one folder per run: `meta.json` (config, seed, commit, hardware), `history.csv`, `metrics.json`, test predictions; `generated/` holds the tables and LaTeX macros |
| `figures/` | PDF + PNG figures from `scripts/make_figures.py` |
| `assets/` | animated banner, pipeline, results card, Grad-CAM GIF |
| `tests/` | unit tests and an end-to-end CPU smoke test (under 1 minute) |
| `docs/` | experiment log |
</details>

<details>
<summary><b>Reproducing every experiment</b></summary>

1. Run `notebooks/01_local_gpu_pcam.ipynb` top to bottom, or `make all` on Linux. Finished runs are skipped,
   so it can be resumed. On the RTX 4060 Laptop one ConvNeXt-T run (3 epochs at 192 px, plus TTA evaluation)
   takes about 50 minutes; the whole notebook about 4.5 hours.
2. Kaggle: `python scripts/kaggle_run.py stage-code`, `push-code`, `stage-kernel`, `push-kernel`, then
   `output` to fetch the results and `submit` to score `submission.csv` (late submission).
3. `python scripts/make_figures.py`, `make_paper_numbers.py` and `make_readme_assets.py` regenerate every
   figure, table and number in this README and in the paper.

Checkpoints are not committed (size); test predictions are, so all tables and ensembles can be rebuilt
without a GPU.
</details>

## Limitations

Patch-level results only (no slide or patient aggregation); data from two Camelyon16 centres; ablations use
one seed; Grad-CAM is coarse (6x6 feature map). This is a research benchmark, not a medical device.

## Paper

<p align="center">
  <a href="Spot-Cancer-Cells-Paper.pdf"><img src="assets/badges/paper_pdf.svg" alt="Paper PDF (two-column)"/></a>
  <a href="paper/index.html"><img src="assets/badges/paper_web.svg" alt="Paper web version"/></a>
</p>

*Where Does the Model Look? On PatchCamelyon, Tissue Outside the Label Window Is Enough to Predict the
Label.* The paper lives in this repository: [`paper/main.tex`](paper/main.tex) (LaTeX source,
two-column arXiv preprint style in `paper/preprint.sty` on top of `paper/arxiv.sty`), [`Spot-Cancer-Cells-Paper.pdf`](Spot-Cancer-Cells-Paper.pdf) (PDF)
and [`paper/index.html`](paper/index.html) (responsive web version with light and dark mode, built from the
same source by `paper/build_html.py`). Every number in both comes from `results/generated/numbers.tex`.
References were checked one by one: [`paper/references_check.md`](paper/references_check.md).

```powershell
.venv\Scripts\python scripts/review_analysis.py
.venv\Scripts\python scripts/make_paper_numbers.py --paper-dir paper
.venv\Scripts\python scripts/make_figures.py --paper-dir paper/figures
cd paper; latexmk -pdf main.tex; cp main.pdf ../Spot-Cancer-Cells-Paper.pdf; cd ..
.venv\Scripts\python paper/build_html.py
```

## Citation

Author: **Azizul Abedin Azmi**, ORCID [0009-0003-5269-6900](https://orcid.org/0009-0003-5269-6900).

Paper (works with any BibTeX style):

```bibtex
@misc{azmi2026wherelook,
  author       = {Azmi, Azizul Abedin},
  title        = {Where Does the Model Look? On {PatchCamelyon}, Tissue Outside the Label Window Is Enough to Predict the Label},
  year         = {2026},
  howpublished = {\url{https://github.com/azizulabedinazmi/Spot-Cancer-Cells-in-Tissue-Slides}},
  note         = {Preprint. Author ORCID: 0009-0003-5269-6900},
  orcid        = {0009-0003-5269-6900}
}
```

Code (`@software` is a biblatex type; classic BibTeX styles treat it as `@misc`):

```bibtex
@software{azmi2026spotcancer,
  author  = {Azmi, Azizul Abedin},
  title   = {Spot Cancer Cells in Tissue Slides: transfer learning and checkable Grad-CAM on PatchCamelyon},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/azizulabedinazmi/Spot-Cancer-Cells-in-Tissue-Slides},
  note    = {Author ORCID: 0009-0003-5269-6900},
  orcid   = {0009-0003-5269-6900}
}
```

BibTeX has no standard ORCID field: the `orcid` field is kept for tools that read it and ignored by the rest,
so the ORCID is also in `note`, which every style prints. `CITATION.cff` carries it too, which GitHub uses for
the "Cite this repository" button.

Please also cite PCam (Veeling et al., 2018, arXiv:1806.03962) and Camelyon16 (Ehteshami Bejnordi et al.,
JAMA 2017, doi:10.1001/jama.2017.14585).

## License and acknowledgments

Code: MIT ([LICENSE](LICENSE)). PCam data: CC0. Competition data: Kaggle competition rules.
Pretrained weights come from timm and keep their own licences. Thanks to the PCam and Camelyon16 authors and
to Kaggle for free GPU time.

## AI-use disclosure

Claude (Opus 5.5, Anthropic), accessed through Claude Code, was used to write and debug code, run
experiments under the author's supervision, generate figures, and draft and edit parts of the manuscript.
The author designed the study, directed all work, verified the code, results and every reference, and takes
full responsibility for the content.
