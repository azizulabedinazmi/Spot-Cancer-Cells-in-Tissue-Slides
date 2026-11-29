"""Drive Kaggle from the laptop with the Kaggle CLI (credentials in ~/.kaggle/kaggle.json, never read here).

    python scripts/kaggle_run.py stage-code                 # tar the package + COMMIT -> data/kaggle_upload/code
    python scripts/kaggle_run.py push-code [--new]          # private dataset <user>/cancerspot-code
    python scripts/kaggle_run.py stage-kernel [--pcam]      # notebook + kernel-metadata.json (GPU T4 x2)
    python scripts/kaggle_run.py push-kernel
    python scripts/kaggle_run.py status | output
    python scripts/kaggle_run.py submit --file results/kaggle/<run>/submission.csv --tag TwoModel -m "msg"
"""

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "data" / "kaggle_upload"
USER = "azizulabedinazmi"
COMP = "histopathologic-cancer-detection"
KERNEL = "cancerspot-t4x2"
KAGGLE = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")


def sh(*args, capture=False):
    print(">", "kaggle", *args, flush=True)
    r = subprocess.run([KAGGLE, *map(str, args)], capture_output=capture, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr if capture else r.returncode)
    return r.stdout if capture else None


def stage_code():
    d = UP / "code"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (ROOT / "COMMIT").write_text(commit or "unknown")
    with tarfile.open(d / "cancerspot_code.tar", "w") as t:
        for name in ("src", "scripts", "configs", "tests", "pyproject.toml", "README.md", "LICENSE", "COMMIT"):
            t.add(ROOT / name, arcname=name, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    (ROOT / "COMMIT").unlink()
    meta = {"title": "cancerspot-code", "id": f"{USER}/cancerspot-code", "licenses": [{"name": "other"}],
            "description": f"cancerspot code (MIT licence). Snapshot of commit {commit}."}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    print("staged", d, "commit", commit)


def stage_kernel(pcam: bool):
    d = UP / "kernel"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    nb = json.loads((ROOT / "notebooks" / "02_kaggle_t4x2.ipynb").read_text(encoding="utf-8"))
    if pcam:
        src = nb["cells"][1]["source"]
        nb["cells"][1]["source"] = src.replace('DATA_SOURCE = "kaggle"', 'DATA_SOURCE = "pcam"')
    (d / "notebook.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    meta = {
        "id": f"{USER}/{KERNEL}" + ("-pcam" if pcam else ""),
        "title": KERNEL + ("-pcam" if pcam else ""),
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{USER}/cancerspot-code"] + (
            ["andrewmvd/metastatic-tissue-classification-patchcamelyon"] if pcam else []),
        "competition_sources": [] if pcam else [COMP],
        "kernel_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("staged", d, meta["id"])


def submissions():
    out = sh("competitions", "submissions", "-c", COMP, "--csv", capture=True)
    lines = [ln for ln in out.splitlines() if "," in ln]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def counts():
    """Row counts of train_labels.csv and sample_submission.csv -> results/kaggle/data_counts.json."""
    import zipfile

    import pandas as pd

    d = ROOT / "data" / "kaggle_meta"
    d.mkdir(parents=True, exist_ok=True)
    res = {}
    for f in ("train_labels.csv", "sample_submission.csv"):
        if not (d / f).exists():
            sh("competitions", "download", "-c", COMP, "-f", f, "-p", d)
            z = d / (f + ".zip")
            if z.exists():
                zipfile.ZipFile(z).extractall(d)
                z.unlink()
        df = pd.read_csv(d / f)
        res[f] = {"rows": len(df)}
        if "label" in df and f == "train_labels.csv":
            res[f]["positives"] = int(df["label"].sum())
    out = ROOT / "results" / "kaggle" / "data_counts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(res)


def submit(file, tag, msg):
    sh("competitions", "submit", "-c", COMP, "-f", file, "-m", msg)
    for _ in range(60):
        time.sleep(20)
        rows = submissions()
        row = next((r for r in rows if r.get("description") == msg), None)
        if row and str(row.get("status", "")).lower().endswith("complete"):
            break
    rec = {"tag": tag, "file": str(file), "message": msg, "date": row.get("date"),
           "public": row.get("publicScore"), "private": row.get("privateScore"), "status": row.get("status")}
    path = ROOT / "results" / "kaggle" / "submissions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    allrec = json.loads(path.read_text()) if path.exists() else []
    allrec.append(rec)
    path.write_text(json.dumps(allrec, indent=2))
    print(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    cmds = ["stage-code", "push-code", "stage-kernel", "push-kernel", "status", "output", "submit", "counts"]
    ap.add_argument("cmd", choices=cmds)
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--pcam", action="store_true")
    ap.add_argument("--file")
    ap.add_argument("--tag", default=None)
    ap.add_argument("-m", "--message", default="cancerspot")
    a = ap.parse_args()
    slug = f"{USER}/{KERNEL}" + ("-pcam" if a.pcam else "")
    if a.cmd == "stage-code":
        stage_code()
    elif a.cmd == "push-code":
        if a.new:
            sh("datasets", "create", "-p", UP / "code")
        else:
            sh("datasets", "version", "-p", UP / "code", "-m", a.message)
    elif a.cmd == "stage-kernel":
        stage_kernel(a.pcam)
    elif a.cmd == "push-kernel":
        sh("kernels", "push", "-p", UP / "kernel")
    elif a.cmd == "status":
        sh("kernels", "status", slug)
    elif a.cmd == "output":
        dst = ROOT / "results" / "kaggle" / slug.split("/")[1]
        dst.mkdir(parents=True, exist_ok=True)
        sh("kernels", "output", slug, "-p", dst)
    elif a.cmd == "counts":
        counts()
    elif a.cmd == "submit":
        submit(a.file, a.tag, a.message)
