"""Execute the Phase 5 analysis notebook in a fresh .venv kernel and keep its outputs.

    PYTHONPATH=src .venv/bin/python -m experiments.execute_phase5_notebook

The notebook reads only tracked results/ files, so it needs no GPU, model, or
MIDV data. It never touches the sealed test records.
"""

import hashlib
import os
import sys

import nbformat
from nbclient import NotebookClient

from .donut_workshop import ROOT, new_run, write_json

NOTEBOOK = ROOT / "notebooks/06_benchmark_analysis.ipynb"


def main():
    run = new_run("phase5_notebook_execution")
    kernel = ROOT / ".cache/jupyter/kernels/kyc-router-phase5"
    kernel.mkdir(parents=True, exist_ok=True)
    write_json(kernel / "kernel.json", {"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                       "display_name": "KYC Router Phase 5", "language": "python"})
    os.environ.update(JUPYTER_PATH=str(ROOT / ".cache/jupyter"), IPYTHONDIR=str(ROOT / ".cache/ipython"),
                      JUPYTER_RUNTIME_DIR=str(ROOT / ".cache/jupyter/runtime"),
                      MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"),
                      PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code = "\n\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    record = {"notebook": str(NOTEBOOK.relative_to(ROOT)), "interpreter": sys.executable,
              "code_sha256": hashlib.sha256(code.encode()).hexdigest()}
    print("RUN", run.relative_to(ROOT), flush=True)
    try:
        NotebookClient(notebook, timeout=600, kernel_name="kyc-router-phase5",
                       resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        nbformat.validate(notebook)
        record["status"] = "completed"
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        nbformat.write(notebook, run / "executed.ipynb")
        write_json(run / "execution.json", record)
    for cell in notebook.cells:  # carry figure descriptions onto rendered images
        if cell.metadata.get("alt"):
            for output in cell.get("outputs", []):
                if "image/png" in output.get("data", {}):
                    output.metadata.setdefault("image/png", {})["alt"] = cell.metadata["alt"]
    notebook.metadata["kernelspec"] ={"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
    nbformat.write(notebook, NOTEBOOK)
    print("COMPLETED", NOTEBOOK.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
