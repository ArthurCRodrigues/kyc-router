"""Execute a table-reading analysis notebook in a fresh .venv kernel and keep its outputs.

    PYTHONPATH=src:. .venv/bin/python -m experiments.execute_notebook notebooks/07_vlm_and_routing.ipynb

Generalizes experiments/execute_phase5_notebook.py (kept for the Phase 5
record) to the contract-v2 notebooks. They read only tracked results/ and
configs/ files, so they need no GPU, model, dataset, or cloud account. The
executed copy and an execution record (interpreter, code hash, status) are
written to outputs/notebook_execution/<run>/, and the notebook is saved in
place with its outputs.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from .donut_workshop import ROOT, new_run, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    args = parser.parse_args()
    path = (ROOT / args.notebook).resolve()
    run = new_run("notebook_execution")
    kernel = ROOT / ".cache/jupyter/kernels/kyc-router"
    kernel.mkdir(parents=True, exist_ok=True)
    write_json(kernel / "kernel.json", {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                       "display_name": "KYC Router", "language": "python"})
    os.environ.update(JUPYTER_PATH=str(ROOT / ".cache/jupyter"), IPYTHONDIR=str(ROOT / ".cache/ipython"),
                      JUPYTER_RUNTIME_DIR=str(ROOT / ".cache/jupyter/runtime"),
                      MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"),
                      PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]))
    notebook = nbformat.read(path, as_version=4)
    code = "\n\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    record = {"notebook": str(path.relative_to(ROOT)), "interpreter": sys.executable,
              "code_sha256": hashlib.sha256(code.encode()).hexdigest()}
    print("RUN", run.relative_to(ROOT), flush=True)
    try:
        NotebookClient(notebook, timeout=600, kernel_name="kyc-router",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        nbformat.validate(notebook)
        record["status"] = "completed"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        nbformat.write(notebook, run / Path(path).name)
        write_json(run / "execution.json", record)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
    nbformat.write(notebook, path)
    print("COMPLETED", path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
