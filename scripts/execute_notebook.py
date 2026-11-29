"""Execute a notebook in place with its outputs saved (no cell timeout).

    python scripts/execute_notebook.py notebooks/01_local_gpu_pcam.ipynb [kernel_name]
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    kernel = sys.argv[2] if len(sys.argv) > 2 else "python3"
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name=kernel, resources={"metadata": {"path": str(path.parent)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
        print("saved", path)
