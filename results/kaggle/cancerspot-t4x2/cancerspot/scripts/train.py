"""Train one model.

    python scripts/train.py --config configs/convnext_tiny_192.yaml --data data/pcam --seed 0
    python scripts/train.py --config configs/smoke.yaml --data data/pcam --set epochs=1 train_limit=2048
"""

import argparse

import yaml

from cancerspot.engine import train
from cancerspot.utils import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides (YAML-parsed)")
    a = ap.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = load_config(a.config, overrides)
    train(cfg, a.data, a.results, a.checkpoints, seed=a.seed, run_name=a.run_name, device=a.device)
