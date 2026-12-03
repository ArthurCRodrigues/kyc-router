"""Add vlm_v1 outcomes to the Phase 5 benchmark and analyze the v2 (OCR/VLM) pair.

    PYTHONPATH=src:. .venv/bin/python -m experiments.build_benchmark_v2 [VLM_RUN_DIR]

Inputs: the tracked Phase 5 table (results/benchmark.csv, train/validation, OCR and
Donut) and a completed outputs/vlm_benchmark run. VLM development records are
scored with the same scorer as Phase 5; the sealed VLM test file is hashed only.
Phase 5's own tracked files are never modified.

Writes:
    results/benchmark_v2.csv            Phase 5 columns + vlm_* columns + v2 pair labels
    results/vlm_field_scores.csv        one row per observation x field for the VLM
    results/analysis_v2/*.csv           three-pipeline and OCR/VLM summaries
    results/vlm_sealed_test_commitment.json
    docs/figures/phase5b/*.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kyc_router.degradation import FAMILIES
from kyc_router.evaluation import score_document
from kyc_router.oracle import identity_bootstrap
from kyc_router.quality import FEATURES
from kyc_router.routing import summarize_route
from kyc_router.schema import REQUIRED_FIELDS
from .build_benchmark import load_references
from .donut_workshop import ROOT, read_json, sha, write_json

PIPELINES = ("ocr", "donut", "vlm")
HARDWARE = {"ocr": "GTX 1650", "donut": "GTX 1650", "vlm": "NVIDIA L4"}
COLORS = {"ocr": "#1f77b4", "donut": "#d62728", "vlm": "#9467bd", "oracle": "#2ca02c"}
SPLITS = ("train", "validation")
REPLICATES = 2000


def latest_run() -> Path:
    runs = sorted(p for p in (ROOT / "outputs/vlm_benchmark").iterdir() if (p / "completion.json").exists())
    return runs[-1]


def score_vlm(records, references):
    columns, fields = [], []
    for r in records:
        scored, document = score_document(references[r["identity_key"]], r["raw_fields"])
        hits = {f["field"]: bool(f["normalized_exact_match"]) for f in scored}
        for f in scored:
            fields.append({"observation_id": r["observation_id"], "split": r["split"], "pipeline": "vlm",
                           "field": f["field"], "normalized_ground_truth": f["normalized_ground_truth"],
                           "normalized_prediction": f["normalized_prediction"], "exact_match": f["normalized_exact_match"],
                           "edit_distance": f["edit_distance"], "reference_characters": f["reference_characters"],
                           "prediction_is_valid": f["prediction_is_valid"], "missing_key": f["missing_key"]})
        columns.append({
            "observation_id": r["observation_id"], "vlm_correct_fields": sum(hits.values()),
            "vlm_field_accuracy": sum(hits.values()) / 7, "vlm_document_em": document["document_exact_match"],
            "vlm_schema_valid": document["schema_is_valid"], "vlm_semantically_valid": bool(r["validation"]["is_valid"]),
            **{f"vlm_em_{f}": hits[f] for f in REQUIRED_FIELDS},
            "vlm_edit_distance": sum(f["edit_distance"] for f in scored),
            "vlm_generated_tokens": r["generated_tokens"], "vlm_structural_failure": r["structural_failure"],
            "vlm_inference_latency_ms": r["inference_latency_ms"],
            "vlm_end_to_end_latency_ms": r["end_to_end_latency_ms"],
            "vlm_raw_prediction": json.dumps(r["raw_fields"], ensure_ascii=False, sort_keys=True),
        })
    return pd.DataFrame(columns), pd.DataFrame(fields)


def subsets(wide):
    for split in SPLITS:
        part = wide.loc[wide.split == split]
        yield split, "controlled_template", part.loc[part.base_source == "template"]
        yield split, "clean_template", part.loc[part.group == "clean_template"]
        yield split, "synthetic", part.loc[part.group == "synthetic"]
        yield split, "photo", part.loc[part.group == "photo"]
        yield split, "all", part


def fixed_table(wide):
    rows = []
    for split, group, part in subsets(wide):
        for kind in PIPELINES:
            s = summarize_route(part, np.zeros(len(part), bool), cheap=kind, costly=kind)
            low, high = identity_bootstrap(
                part, lambda t, k=kind: summarize_route(t, np.zeros(len(t), bool), cheap=k, costly=k)["macro_field_em"],
                replicates=REPLICATES)
            rows.append({"split": split, "group": group, "pipeline": kind, "hardware": HARDWARE[kind],
                         "observations": len(part), "correct_fields": s["correct_fields"],
                         "field_samples": s["field_samples"], "macro_field_em": s["macro_field_em"],
                         "macro_field_em_ci_low": low, "macro_field_em_ci_high": high,
                         "cer": s["cer"], "document_em": s["document_em"], "zero_correct": s["zero_correct"],
                         **{f"em_{f}": s[f"em_{f}"] for f in REQUIRED_FIELDS},
                         "median_end_to_end_ms": s["median_latency_ms"], "p95_end_to_end_ms": s["p95_latency_ms"],
                         "semantically_invalid": int((~part[f"{kind}_semantically_valid"].astype(bool)).sum())})
    return pd.DataFrame(rows)


def pair_table(wide, cheap="ocr", costly="vlm"):
    """Always-cheap, always-costly, oracle, and oracle gain with identity-bootstrap intervals."""
    rows = []
    for split, group, part in subsets(wide):
        def choice(name, t):
            if name == "oracle":
                return (t[f"{costly}_correct_fields"] > t[f"{cheap}_correct_fields"]).to_numpy()
            return np.full(len(t), name == f"always_{costly}")

        names = (f"always_{cheap}", f"always_{costly}", "oracle")
        summaries = {n: summarize_route(part, choice(n, part), cheap=cheap, costly=costly) for n in names}
        stronger = max(names[:2], key=lambda n: summaries[n]["macro_field_em"])

        def em(name):
            return lambda t: summarize_route(t, choice(name, t), cheap=cheap, costly=costly)["macro_field_em"]

        for name in names:
            low, high = identity_bootstrap(part, em(name), replicates=REPLICATES)
            rows.append({"pair": f"{cheap}/{costly}", "split": split, "group": group, "strategy": name,
                         **summaries[name], "macro_field_em_ci_low": low, "macro_field_em_ci_high": high,
                         "stronger_fixed": stronger})
        low, high = identity_bootstrap(part, lambda t: em("oracle")(t) - em(stronger)(t), replicates=REPLICATES)
        rows.append({"pair": f"{cheap}/{costly}", "split": split, "group": group,
                     "strategy": "oracle_gain_over_stronger_fixed",
                     "macro_field_em": summaries["oracle"]["macro_field_em"] - summaries[stronger]["macro_field_em"],
                     "macro_field_em_ci_low": low, "macro_field_em_ci_high": high, "observations": len(part),
                     "stronger_fixed": stronger})
    return pd.DataFrame(rows)


def severity_curves(wide):
    template = wide.loc[wide.base_source == "template"]
    rows = []
    for split in SPLITS:
        part = template.loc[template.split == split]
        clean = part.loc[part.severity == 0]
        for family in FAMILIES:
            for severity in range(6):
                cell = clean if severity == 0 else part.loc[(part.degradation_family == family) & (part.severity == severity)]
                row = {"split": split, "family": family, "severity": severity, "observations": len(cell),
                       "field_samples": 7 * len(cell)}
                for kind in PIPELINES:
                    row[f"{kind}_correct_fields"] = int(cell[f"{kind}_correct_fields"].sum())
                    row[f"{kind}_macro_field_em"] = cell[f"{kind}_correct_fields"].sum() / (7 * len(cell))
                    row[f"{kind}_median_ms"] = cell[f"{kind}_end_to_end_latency_ms"].median()
                row.update({p: int((cell.v2_preference == p).sum()) for p in ("ocr_better", "tie", "vlm_better")})
                rows.append(row)
    return pd.DataFrame(rows)


def outcome_table(wide, fields):
    rows = []
    for split, group, part in subsets(wide):
        row = {"split": split, "group": group, "observations": len(part)}
        row.update({f"document_{k}": int((part.v2_outcome == k).sum())
                    for k in ("both_correct", "ocr_only", "vlm_only", "both_wrong")})
        row.update({k: int((part.v2_preference == k).sum()) for k in ("ocr_better", "tie", "vlm_better")})
        f = fields.loc[fields.observation_id.isin(set(part.observation_id)) & fields.pipeline.isin(("ocr", "vlm"))]
        pair = f.pivot(index=["observation_id", "field"], columns="pipeline", values="exact_match").astype(bool)
        row.update({"field_both_correct": int((pair.ocr & pair.vlm).sum()),
                    "field_ocr_only": int((pair.ocr & ~pair.vlm).sum()),
                    "field_vlm_only": int((~pair.ocr & pair.vlm).sum()),
                    "field_both_wrong": int((~pair.ocr & ~pair.vlm).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def capture_table(wide):
    photo = wide.loc[wide.group == "photo"]
    rows = []
    for (split, condition), cell in photo.groupby(["split", "capture_condition"]):
        rows.append({"split": split, "capture_condition": condition, "observations": len(cell),
                     "field_samples": 7 * len(cell),
                     **{f"{k}_correct_fields": int(cell[f"{k}_correct_fields"].sum()) for k in PIPELINES}})
    return pd.DataFrame(rows)


def figures(wide, curves, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    val = curves.loc[curves.split == "validation"]
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(17, 3.6), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        cell = val.loc[val.family == family]
        for kind in PIPELINES:
            ax.plot(cell.severity, 100 * cell[f"{kind}_macro_field_em"], marker="o", color=COLORS[kind], label=kind)
        ax.set_title(family)
        ax.set_xlabel("severity")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("validation Macro Field EM (%)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Validation accuracy vs degradation severity, three frozen pipelines (15 identities each point)")
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_severity_v2.png", dpi=120)
    plt.close(fig)

    part = wide.loc[wide.split == "validation"]
    fig, ax = plt.subplots(figsize=(7, 4))
    data = [part[f"{k}_end_to_end_latency_ms"] / 1000 for k in PIPELINES]
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, 4), [f"{k}\n({HARDWARE[k]})" for k in PIPELINES])
    ax.set_yscale("log")
    ax.set_ylabel("end-to-end seconds per card (log)")
    ax.set_title("Per-request cost: measured on different hardware, not a like-for-like model race")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "latency_three_pipelines.png", dpi=120)
    plt.close(fig)

    template = part.loc[part.base_source == "template"]
    grid = np.zeros((8, 8), int)
    for o, v in zip(template.ocr_correct_fields, template.vlm_correct_fields):
        grid[o, v] += 1
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(np.log1p(grid), cmap="Purples", origin="lower")
    for i in range(8):
        for j in range(8):
            if grid[i, j]:
                ax.text(j, i, grid[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("VLM correct fields")
    ax.set_ylabel("OCR correct fields")
    ax.set_title("Validation templates: OCR vs VLM per observation")
    fig.tight_layout()
    fig.savefig(out / "success_matrix_ocr_vlm.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?")
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--figures", default=str(ROOT / "docs/figures/phase5b"))
    args = parser.parse_args()
    run = Path(args.run) if args.run else latest_run()
    results = Path(args.results)
    sealed = read_json(run / "SEALED.json")
    assert sha(run / sealed["file"]) == sealed["sha256"], "sealed VLM test file changed"

    records = [json.loads(line) for line in (run / "development_records.jsonl").open()]
    assert len(records) == 2295 and {r["split"] for r in records} == set(SPLITS)
    vlm, vlm_fields = score_vlm(records, load_references(SPLITS))
    wide = pd.read_csv(ROOT / "results/benchmark.csv", keep_default_na=False, na_values=[""])
    wide = wide.merge(vlm, on="observation_id", how="left", validate="one_to_one")
    assert wide.vlm_correct_fields.notna().all()
    wide["v2_preference"] = np.select([wide.vlm_correct_fields > wide.ocr_correct_fields,
                                       wide.ocr_correct_fields > wide.vlm_correct_fields],
                                      ["vlm_better", "ocr_better"], "tie")
    wide["v2_oracle_route"] = np.where(wide.vlm_correct_fields > wide.ocr_correct_fields, "vlm", "ocr")
    wide["v2_oracle_correct_fields"] = wide[["ocr_correct_fields", "vlm_correct_fields"]].max(axis=1)
    wide["v2_outcome"] = [{(True, True): "both_correct", (True, False): "ocr_only", (False, True): "vlm_only",
                           (False, False): "both_wrong"}[(bool(o), bool(v))]
                          for o, v in zip(wide.ocr_document_em, wide.vlm_document_em)]
    wide = wide.sort_values("observation_id").reset_index(drop=True)

    fields = pd.concat([pd.read_csv(ROOT / "results/field_scores.csv", keep_default_na=False, na_values=[""]),
                        vlm_fields], ignore_index=True)
    analysis = results / "analysis_v2"
    analysis.mkdir(parents=True, exist_ok=True)
    wide.to_csv(results / "benchmark_v2.csv", index=False)
    vlm_fields.sort_values(["observation_id", "field"]).to_csv(results / "vlm_field_scores.csv", index=False)
    fixed_table(wide).to_csv(analysis / "fixed_pipelines.csv", index=False)
    pd.concat([pair_table(wide, "ocr", "vlm"), pair_table(wide, "ocr", "donut")]).to_csv(
        analysis / "pair_strategies.csv", index=False)
    curves = severity_curves(wide)
    curves.to_csv(analysis / "severity_curves.csv", index=False)
    outcome_table(wide, fields).to_csv(analysis / "outcome_matrix_ocr_vlm.csv", index=False)
    capture_table(wide).to_csv(analysis / "capture_conditions.csv", index=False)
    write_json(results / "vlm_sealed_test_commitment.json", {
        "vlm_benchmark_run": f"outputs/vlm_benchmark/{run.name}", "sealed_file": sealed["file"],
        "sha256": sealed["sha256"], "rows": sealed["rows"], "rule": sealed["rule"]})
    figures(wide, curves, Path(args.figures))
    print("WROTE", results / "benchmark_v2.csv", len(wide), "rows")


if __name__ == "__main__":
    main()
