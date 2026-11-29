"""Convert raw data to memory-mappable .npy arrays.

    python scripts/prepare_data.py pcam   --raw data/pcam_raw --out data/pcam
    python scripts/prepare_data.py kaggle --raw /kaggle/input/histopathologic-cancer-detection --out /kaggle/temp/hcd
"""

import argparse
import json

from cancerspot.data import prepare_kaggle, prepare_pcam

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["pcam", "kaggle"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.source == "pcam":
        counts = prepare_pcam(a.raw, a.out)
    else:
        counts = prepare_kaggle(a.raw, a.out, val_frac=a.val_frac, workers=a.workers)
    print(json.dumps(counts))
