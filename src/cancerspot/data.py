"""Data preparation and fast batch loading.

Both sources are converted once into uncompressed uint8 `.npy` arrays of shape (N, 96, 96, 3)
plus a label vector. Training then reads random batches straight from a memory map, so the
CPU only copies bytes and all augmentation runs on the GPU (see `augment.py`).

Sources
- PCam (Veeling et al. 2018): official train / valid / test HDF5 splits, no slide overlap.
- Kaggle "Histopathologic Cancer Detection": train/*.tif + train_labels.csv, test/*.tif.
"""

from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image

SPLITS = ("train", "valid", "test")

# file names in the official release (and the andrewmvd Kaggle mirror, which renames the x files)
_PCAM_X = {
    "train": ["camelyonpatch_level_2_split_train_x.h5", "training_split.h5"],
    "valid": ["camelyonpatch_level_2_split_valid_x.h5", "validation_split.h5"],
    "test": ["camelyonpatch_level_2_split_test_x.h5", "test_split.h5"],
}
_PCAM_Y = {s: [f"camelyonpatch_level_2_split_{s}_y.h5"] for s in SPLITS}


def _find(root: Path, names: list[str]) -> Path:
    for n in names:
        hits = sorted(root.rglob(n))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {root}")


def _first_dataset(f: h5py.File) -> h5py.Dataset:
    for k in ("x", "y"):
        if k in f:
            return f[k]
    return f[list(f.keys())[0]]


def prepare_pcam(raw_dir: str | Path, out_dir: str | Path, chunk: int = 8192) -> dict:
    """Convert PCam HDF5 splits to `{split}_x.npy` (uint8) and `{split}_y.npy` (uint8)."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        x_out, y_out = out_dir / f"{split}_x.npy", out_dir / f"{split}_y.npy"
        if x_out.exists() and y_out.exists():
            counts[split] = int(np.load(y_out, mmap_mode="r").shape[0])
            continue
        with h5py.File(_find(raw_dir, _PCAM_Y[split]), "r") as fy:
            y = np.asarray(_first_dataset(fy)).reshape(-1).astype(np.uint8)
        with h5py.File(_find(raw_dir, _PCAM_X[split]), "r") as fx:
            dx = _first_dataset(fx)
            assert dx.shape[1:] == (96, 96, 3) and dx.shape[0] == len(y), dx.shape
            mm = np.lib.format.open_memmap(x_out, mode="w+", dtype=np.uint8, shape=dx.shape)
            for i in range(0, dx.shape[0], chunk):
                mm[i : i + chunk] = dx[i : i + chunk]
            mm.flush()
            del mm
        np.save(y_out, y)
        counts[split] = len(y)
    return counts


def _read_tif(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _fill_from_tifs(paths: list[str], out: Path, workers: int) -> None:
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(paths), 96, 96, 3))
    with Pool(workers) as pool:
        for i, arr in enumerate(pool.imap(_read_tif, paths, chunksize=256)):
            mm[i] = arr
    mm.flush()
    del mm


def prepare_kaggle(
    comp_dir: str | Path, out_dir: str | Path, val_frac: float = 0.1, seed: int = 0, workers: int = 4
) -> dict:
    """Kaggle competition -> train/valid/test arrays. Valid is a stratified random holdout.

    The competition does not publish slide ids, so this holdout can share slides with train and
    is optimistic; PCam's official splits are used for every number we report as a benchmark.
    """
    comp_dir, out_dir = Path(comp_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(comp_dir / "train_labels.csv")
    rng = np.random.default_rng(seed)
    is_val = np.zeros(len(labels), dtype=bool)
    for cls in (0, 1):
        idx = np.flatnonzero(labels["label"].to_numpy() == cls)
        is_val[rng.choice(idx, int(round(val_frac * len(idx))), replace=False)] = True
    parts = {"train": labels[~is_val], "valid": labels[is_val]}
    for split, df in parts.items():
        if not (out_dir / f"{split}_x.npy").exists():
            _fill_from_tifs([str(comp_dir / "train" / f"{i}.tif") for i in df["id"]], out_dir / f"{split}_x.npy", workers)
            np.save(out_dir / f"{split}_y.npy", df["label"].to_numpy().astype(np.uint8))
        df[["id"]].to_csv(out_dir / f"{split}_ids.csv", index=False)
    sub = pd.read_csv(comp_dir / "sample_submission.csv")
    if not (out_dir / "test_x.npy").exists():
        _fill_from_tifs([str(comp_dir / "test" / f"{i}.tif") for i in sub["id"]], out_dir / "test_x.npy", workers)
    sub[["id"]].to_csv(out_dir / "test_ids.csv", index=False)
    return {"train": len(parts["train"]), "valid": len(parts["valid"]), "test": len(sub)}


class ArraySplit:
    """Memory-mapped (x, y) pair for one split."""

    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.x_path = data_dir / f"{split}_x.npy"
        self.x = np.load(self.x_path, mmap_mode="r")
        y_path = data_dir / f"{split}_y.npy"
        self.y = np.load(y_path) if y_path.exists() else None

    def __len__(self) -> int:
        return self.x.shape[0]


class BatchDataset(torch.utils.data.Dataset):
    """Each item is a whole batch (uint8 NHWC tensor, float labels). Use with batch_size=None.

    Indices inside a batch are sorted so memory-mapped reads are mostly sequential.
    The memmap is opened lazily so DataLoader workers (spawned on Windows) each open their own.
    """

    def __init__(self, x_path: Path, y: np.ndarray | None, batch_size: int, shuffle: bool, seed: int = 0,
                 subset: np.ndarray | None = None):
        self.x_path, self.y = Path(x_path), y
        self.batch_size, self.shuffle, self.seed = batch_size, shuffle, seed
        self.base = subset if subset is not None else np.arange(np.load(x_path, mmap_mode="r").shape[0])
        self.epoch = 0
        self._x = None
        self._order = self.base

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if self.shuffle:
            rng = np.random.default_rng(self.seed * 1000 + epoch)
            self._order = rng.permutation(self.base)
        else:
            self._order = self.base

    def __len__(self) -> int:
        n = len(self.base)
        return n // self.batch_size if self.shuffle else -(-n // self.batch_size)

    def __getitem__(self, i: int):
        if self._x is None:
            self._x = np.load(self.x_path, mmap_mode="r")
        idx = np.sort(self._order[i * self.batch_size : (i + 1) * self.batch_size])
        xb = torch.from_numpy(np.ascontiguousarray(self._x[idx]))
        yb = torch.from_numpy(self.y[idx].astype(np.float32)) if self.y is not None else torch.empty(0)
        return xb, yb, torch.from_numpy(idx)


def make_loader(ds: BatchDataset, workers: int) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        ds,
        batch_size=None,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        prefetch_factor=4 if workers > 0 else None,
    )
