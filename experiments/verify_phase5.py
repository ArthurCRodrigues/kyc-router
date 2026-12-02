"""Audit Phase 5 evidence without rerunning GPU inference.

    PYTHONPATH=src .venv/bin/python -m experiments.verify_phase5

Checks that the adopted benchmark run is intact and was produced by the current
source, that the tracked results rebuild byte-for-byte, that the sealed test
file still matches its commitment, that frozen thresholds match their
calibration evidence, that the notebook executed, that tests pass, and that
documentation links resolve. Writes outputs/phase5_closure/<timestamp>/audit.json.
"""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote

from .donut_workshop import ROOT, new_run, read_json, sha, write_json

BENCHMARK_RUN = "20261127T113305588897Z"
CALIBRATION_RUN = "outputs/phase5_calibration/20261127T113104959306Z"
PHASE4_COMPARISON = "outputs/phase4_comparison/20261015T124404754152Z"
NOTEBOOK = "notebooks/06_benchmark_analysis.ipynb"
TRACKED_RESULTS = [
    "benchmark.csv", "pipeline_records.csv", "field_scores.csv", "sealed_test_commitment.json",
    "analysis/fixed_pipelines.csv", "analysis/per_field.csv", "analysis/severity_curves.csv",
    "analysis/outcome_matrix.csv", "analysis/strategies.csv", "analysis/capture_conditions.csv",
    "analysis/build_checks.json",
]


def check_links():
    documents = [ROOT / "README.md", ROOT / "PROJECT.md", ROOT / "EXPERIMENT_DESIGN.md", ROOT / "AGENTS.md"]
    documents += sorted((ROOT / "docs").rglob("*.md"))
    links, broken = 0, []
    for path in documents:
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = unquote(target.strip("<>").split("#")[0])
            if target:
                links += 1
                if not (path.parent / target).exists():
                    broken.append({"file": str(path.relative_to(ROOT)), "target": target})
    return links, broken


def main():
    audit = new_run("phase5_closure")
    checks = {}
    run = ROOT / "outputs/phase5_benchmark" / BENCHMARK_RUN

    recorded = read_json(run / "source_hashes.json")
    changed = [name for name, digest in recorded.items() if sha(ROOT / name) != digest]
    assert not changed, f"Changed since the benchmark run: {changed}"
    assert all(sha(run / "sources" / n) == d for n, d in recorded.items())
    checks["benchmark_sources_unchanged"] = len(recorded)

    phase4 = read_json(ROOT / PHASE4_COMPARISON / "source_hashes.json")
    frozen = {n: d for n, d in phase4.items() if n.startswith(("src/", "configs/"))}
    assert all(sha(ROOT / n) == d for n, d in frozen.items()), "A Phase 4 frozen file changed."
    checks["phase4_frozen_files_unchanged"] = sorted(frozen)

    proposal = read_json(ROOT / CALIBRATION_RUN / "proposal.json")
    config = read_json(ROOT / "configs/quality_features_v1.json")
    assert (proposal["dark_threshold"], proposal["bright_threshold"]) == (config["dark_threshold"], config["bright_threshold"])
    assert not proposal["pipeline_outcomes_used"] and not proposal["test_opened"]
    checks["thresholds_match_calibration"] = [config["dark_threshold"], config["bright_threshold"]]

    commitment = read_json(ROOT / "results/sealed_test_commitment.json")
    assert commitment["run_id"] == BENCHMARK_RUN and not commitment["scored"]
    assert sha(run / "sealed_test/records.jsonl") == commitment["sealed_records_sha256"]
    checks["sealed_test_commitment_intact"] = commitment["sealed_records_sha256"]

    with tempfile.TemporaryDirectory() as directory:
        results, figures = Path(directory) / "results", Path(directory) / "figures"
        subprocess.run([sys.executable, "-m", "experiments.build_benchmark", str(run),
                        "--results", str(results), "--figures", str(figures)],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        mismatched = [n for n in TRACKED_RESULTS if sha(results / n) != sha(ROOT / "results" / n)]
        figure_names = sorted(p.name for p in figures.glob("*.png"))
        assert figure_names == sorted(p.name for p in (ROOT / "docs/figures/phase5").glob("*.png"))
    assert not mismatched, f"Tracked results differ from a rebuild: {mismatched}"
    checks["results_rebuild_identically"] = TRACKED_RESULTS
    checks["figures_present"] = figure_names

    notebook = json.loads((ROOT / NOTEBOOK).read_text())
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert code and all(c.get("execution_count") for c in code), "Notebook has unexecuted cells."
    assert not any(o.get("output_type") == "error" for c in code for o in c.get("outputs", []))
    checks["notebook_code_cells_executed"] = len(code)

    tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                           cwd=ROOT, capture_output=True, text=True)
    (audit / "unit_tests.txt").write_text(tests.stdout + tests.stderr)
    assert tests.returncode == 0, tests.stderr[-2000:]
    checks["unit_tests_passed"] = int(re.search(r"Ran (\d+) tests", tests.stderr).group(1))

    links, broken = check_links()
    assert not broken, broken
    checks["documentation_links"] = links
    checks["git_diff_check"] = subprocess.run(["git", "diff", "--check"], cwd=ROOT).returncode == 0
    assert checks["git_diff_check"]

    write_json(audit / "audit.json", {"status": "passed", "benchmark_run": BENCHMARK_RUN,
                                      "checks": checks, "test_scored": False})
    print("PHASE 5 AUDIT PASSED", audit.relative_to(ROOT))
    print(json.dumps(checks, indent=1)[:3000])


if __name__ == "__main__":
    main()
