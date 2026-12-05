# Linux/macOS helpers. On Windows run the same python commands from the notebook or a shell.
PY ?= python
DATA ?= data/pcam

setup:
	$(PY) -m pip install -e ".[dev]"
test:
	$(PY) -m pytest -q
lint:
	ruff check src scripts tests
data:
	$(PY) scripts/prepare_data.py pcam --raw data/pcam_raw --out $(DATA)
train:
	for s in 0 1 2; do $(PY) scripts/train.py --config configs/convnext_tiny_192.yaml --data $(DATA) --seed $$s; done
	for c in effnet_b2_192 convnext_tiny_96 convnext_tiny_192_nohed; do $(PY) scripts/train.py --config configs/$$c.yaml --data $(DATA) --seed 0; done
eval:
	$(PY) scripts/ensemble.py --runs results/convnext_tiny_192_seed0 results/convnext_tiny_192_seed1 results/convnext_tiny_192_seed2 --data $(DATA) --out results/ensemble_convnext3
	$(PY) scripts/ensemble.py --runs results/convnext_tiny_192_seed0 results/convnext_tiny_192_seed1 results/convnext_tiny_192_seed2 results/effnet_b2_192_seed0 --data $(DATA) --out results/ensemble_convnext3_effnet
	$(PY) scripts/gradcam_analysis.py --ckpt checkpoints/convnext_tiny_192_seed0/best.pt --data $(DATA) --out results/gradcam_convnext_tiny_192_seed0
	$(PY) scripts/gradcam_analysis.py --ckpt checkpoints/effnet_b2_192_seed0/best.pt --data $(DATA) --out results/gradcam_effnet_b2_192_seed0
figures:
	$(PY) scripts/review_analysis.py
	$(PY) scripts/make_figures.py --data $(DATA)
	$(PY) scripts/make_paper_numbers.py
	$(PY) scripts/make_readme_assets.py
notebooks:
	$(PY) scripts/build_notebooks.py
all: data train eval figures
.PHONY: setup test lint data train eval figures notebooks all
