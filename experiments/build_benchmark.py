"""Score development records and build the Phase 5 benchmark tables and figures.

    PYTHONPATH=src .venv/bin/python -m experiments.build_benchmark [RUN_DIR]

Reads the newest completed outputs/phase5_benchmark run by default. Scores train
and validation records only, with the shared Phase 3 scorer. The sealed test
file is hashed, never opened. Deterministic: rebuilding from the same run writes
identical tables (``--results``/``--figures`` redirect output for audits).

Writes:
    results/benchmark.csv              one row per observation, both pipelines side by side
    results/pipeline_records.csv       one row per observation x pipeline (contract section 16)
    results/field_scores.csv           one row per observation x pipeline x field
    results/analysis/*.csv             summaries used by the experiment report
    results/sealed_test_commitment.json
    docs/figures/phase5/*.png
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
from kyc_router.normalization import normalize_document_values
from kyc_router.oracle import (PIPELINES, identity_bootstrap, oracle_route, outcome_category, preference,
                               summarize_strategy)
from kyc_router.quality import FEATURES
from kyc_router.schema import RAW_TO_CANONICAL, REQUIRED_FIELDS
from .benchmark_data import DOCUMENT_TYPE, read_manifest
from .donut_workshop import ROOT, read_json, sha, write_json

PHASE4_COMPARISON = ROOT / "outputs/phase4_comparison/20261015T124404754152Z"
MODEL_VERSION = {"ocr": "ocr_v1", "donut": "donut_v1"}
SPLITS = ("train", "validation")
COLORS = {"ocr": "#1f77b4", "donut": "#d62728", "oracle": "#2ca02c"}
BOOTSTRAP_REPLICATES = 2000


def load_references(splits=SPLITS) -> dict:
    """Raw reference strings for train/validation identities only."""
    if not set(splits) <= set(SPLITS):
        raise PermissionError("Test references stay sealed in Phase 5.")
    manifest = read_manifest()
    chosen = manifest.loc[manifest.split.isin(splits)]
    meta = read_json(ROOT / f"data/raw/templates/annotations/{DOCUMENT_TYPE}.json")["_via_img_metadata"]
    by_name = {r["filename"]: r for r in meta.values()}
    references = {}
    for row in chosen.itertuples():
        regions = by_name[f"{row.sample_id}.jpg"]["regions"]
        raw = {}
        for raw_name, canonical in RAW_TO_CANONICAL.items():
            matches = [r for r in regions if r["region_attributes"].get("field_name") == raw_name]
            assert len(matches) == 1, raw_name
            raw[canonical] = matches[0]["region_attributes"]["value"]
        references[row.identity_key] = raw
    return references


def latest_run() -> Path:
    runs = sorted(p for p in (ROOT / "outputs/phase5_benchmark").iterdir() if (p / "completion.json").exists())
    if not runs:
        raise FileNotFoundError("No completed Phase 5 benchmark run.")
    return runs[-1]


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def group_of(row) -> str:
    if row["base_source"] == "photo":
        return "photo"
    return "clean_template" if row["severity"] == 0 else "synthetic"


def verify_run(run: Path) -> dict:
    completion = read_json(run / "completion.json")
    assert completion["status"] == "completed" and not completion["test_scored"]
    assert sha(run / "development_records.jsonl") == completion["development_records_sha256"]
    assert sha(run / "observations.jsonl") == completion["observations_sha256"]
    sealed = read_json(run / "sealed_test/SEALED.json")
    assert sha(run / "sealed_test/records.jsonl") == sealed["records_sha256"] == completion["sealed_test_records_sha256"]
    for name, digest in read_json(run / "source_hashes.json").items():
        assert sha(run / "sources" / name) == digest, name
    return {"completion": completion, "sealed": sealed}


def score_records(observations: pd.DataFrame, records: list, references: dict):
    obs = observations.set_index("observation_id")
    long_rows, field_rows = [], []
    for record in records:
        meta = obs.loc[record["observation_id"]]
        truth = normalize_document_values(references[record["identity_key"]])
        fields, document = score_document(truth, record["raw_fields"])
        kind = record["pipeline"]
        hits = {f["field"]: bool(f["normalized_exact_match"]) for f in fields}
        for f in fields:
            field_rows.append({
                "observation_id": record["observation_id"], "split": record["split"], "pipeline": kind,
                "field": f["field"], "normalized_ground_truth": f["normalized_ground_truth"],
                "normalized_prediction": f["normalized_prediction"], "exact_match": f["normalized_exact_match"],
                "edit_distance": f["edit_distance"], "reference_characters": f["reference_characters"],
                "prediction_is_valid": f["prediction_is_valid"], "missing_key": f["missing_key"],
            })
        long_rows.append({
            "observation_id": record["observation_id"], "identity_key": record["identity_key"],
            "split": record["split"], "base_source": meta["base_source"],
            "capture_device": meta["capture_device"], "capture_condition": meta["capture_condition"],
            "degradation_family": meta["degradation_family"], "degradation_direction": meta["exposure_direction"],
            "severity": int(meta["severity"]),
            "degradation_parameters": json.dumps(meta["parameter_values"], sort_keys=True),
            **{name: meta[name] for name in FEATURES},
            "pipeline": kind,
            "raw_prediction": json.dumps(record["raw_fields"], ensure_ascii=False, sort_keys=True),
            "normalized_prediction": json.dumps({f["field"]: f["normalized_prediction"] for f in fields}, ensure_ascii=False),
            "per_field_exact_match": json.dumps(hits),
            "correct_field_count": sum(hits.values()),
            "character_edits": sum(f["edit_distance"] for f in fields),
            "reference_characters": sum(f["reference_characters"] for f in fields),
            "document_exact_match": document["document_exact_match"],
            "schema_valid": document["schema_is_valid"],
            "structural_failure": document["structural_failure"],
            "semantically_valid": bool(record["validation"]["is_valid"]),
            "generated_tokens": record["generated_tokens"],
            "inference_latency_ms": record["inference_latency_ms"],
            "end_to_end_latency_ms": record["end_to_end_latency_ms"],
            "run_position": record["run_position"],
            "model_version": MODEL_VERSION[kind], "experiment_version": "benchmark_v1",
        })
    return pd.DataFrame(long_rows), pd.DataFrame(field_rows)


def widen(observations: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    keep = ["observation_id", "identity_key", "split", "sample_id", "base_source", "capture_device",
            "capture_condition", "degradation_family", "exposure_direction", "severity", "parameter_values",
            "pixel_sha256", *FEATURES, "feature_latency_ms"]
    wide = observations.loc[observations.split.isin(SPLITS), keep].copy()
    wide["parameter_values"] = wide["parameter_values"].map(lambda v: json.dumps(v, sort_keys=True))
    wide["group"] = wide.apply(group_of, axis=1)
    for kind in PIPELINES:
        part = long.loc[long.pipeline == kind].set_index("observation_id")
        hits = part["per_field_exact_match"].map(json.loads)
        columns = {
            f"{kind}_correct_fields": part["correct_field_count"],
            f"{kind}_field_accuracy": part["correct_field_count"] / len(REQUIRED_FIELDS),
            f"{kind}_document_em": part["document_exact_match"],
            f"{kind}_schema_valid": part["schema_valid"],
            f"{kind}_semantically_valid": part["semantically_valid"],
            **{f"{kind}_em_{f}": hits.map(lambda h, f=f: h[f]) for f in REQUIRED_FIELDS},
            f"{kind}_edit_distance": part["character_edits"],
            f"{kind}_generated_tokens": part["generated_tokens"],
            f"{kind}_inference_latency_ms": part["inference_latency_ms"],
            f"{kind}_end_to_end_latency_ms": part["end_to_end_latency_ms"],
        }
        wide = wide.join(pd.DataFrame(columns), on="observation_id")
        if kind == "ocr":
            wide = wide.join(part["reference_characters"], on="observation_id")
    assert wide.notna()[[c for c in wide if c.startswith(("ocr_", "donut_"))]].all().all()
    wide["preference"] = [preference(o, d) for o, d in zip(wide.ocr_correct_fields, wide.donut_correct_fields)]
    wide["oracle_route"] = [oracle_route(o, d) for o, d in zip(wide.ocr_correct_fields, wide.donut_correct_fields)]
    wide["oracle_correct_fields"] = wide[["ocr_correct_fields", "donut_correct_fields"]].max(axis=1)
    wide["outcome"] = [outcome_category(o, d) for o, d in zip(wide.ocr_document_em, wide.donut_document_em)]
    return wide.sort_values("observation_id").reset_index(drop=True)


def check_phase4_parity(wide: pd.DataFrame, records: list) -> dict:
    """Clean validation inputs must reproduce Phase 4's retained raw outputs exactly."""
    by_key = {(r["observation_id"], r["pipeline"]): r for r in records}
    checked = 0
    for kind in PIPELINES:
        for old in read_json(PHASE4_COMPARISON / f"{kind}_predictions.json"):
            oid = f"{old['identity_key']}/{old['source']}/none/0"
            row = wide.loc[wide.observation_id == oid].iloc[0]
            assert row.pixel_sha256 == old["pixel_sha256"], oid
            assert by_key[oid, kind]["raw_fields"] == old["raw_fields"], (kind, oid)
            checked += 1
    return {"phase4_run": str(PHASE4_COMPARISON.relative_to(ROOT)), "matching_raw_outputs": checked}


def subsets(wide):
    for split in SPLITS:
        part = wide.loc[wide.split == split]
        yield split, "controlled_template", part.loc[part.base_source == "template"]
        yield split, "clean_template", part.loc[part.group == "clean_template"]
        yield split, "synthetic", part.loc[part.group == "synthetic"]
        yield split, "photo", part.loc[part.group == "photo"]


def strategy_table(wide):
    rows = []
    for split, group, part in subsets(wide):
        oracle = part.donut_correct_fields > part.ocr_correct_fields
        choices = {"always_ocr": np.zeros(len(part), bool), "always_donut": np.ones(len(part), bool),
                   "oracle": oracle.to_numpy()}
        summaries = {name: summarize_strategy(part, choice) for name, choice in choices.items()}
        stronger = max(("always_ocr", "always_donut"), key=lambda s: summaries[s]["macro_field_em"])

        def em(name):
            def statistic(sample):
                choice = (sample.donut_correct_fields > sample.ocr_correct_fields if name == "oracle"
                          else np.full(len(sample), name == "always_donut"))
                return summarize_strategy(sample, choice)["macro_field_em"]
            return statistic

        def gain(sample):
            return em("oracle")(sample) - em(stronger)(sample)

        for name, summary in summaries.items():
            low, high = identity_bootstrap(part, em(name), replicates=BOOTSTRAP_REPLICATES)
            rows.append({"split": split, "group": group, "strategy": name, **summary,
                         "macro_field_em_ci_low": low, "macro_field_em_ci_high": high,
                         "stronger_fixed": stronger})
        low, high = identity_bootstrap(part, gain, replicates=BOOTSTRAP_REPLICATES)
        rows.append({"split": split, "group": group, "strategy": "oracle_gain_over_stronger_fixed",
                     "macro_field_em": summaries["oracle"]["macro_field_em"] - summaries[stronger]["macro_field_em"],
                     "macro_field_em_ci_low": low, "macro_field_em_ci_high": high,
                     "observations": len(part), "stronger_fixed": stronger})
    return pd.DataFrame(rows)


def fixed_summary(wide, fields):
    rows, per_field = [], []
    for split, group, part in subsets(wide):
        for kind in PIPELINES:
            ids = set(part.observation_id)
            f = fields.loc[(fields.pipeline == kind) & fields.observation_id.isin(ids)]
            rows.append({
                "split": split, "group": group, "pipeline": kind, "observations": len(part),
                "identities": part.identity_key.nunique(), "field_samples": len(f),
                "correct_fields": int(f.exact_match.sum()),
                "macro_field_em": f.groupby("field").exact_match.mean().mean(),
                "edit_distance": int(f.edit_distance.sum()), "reference_characters": int(f.reference_characters.sum()),
                "cer": f.edit_distance.sum() / f.reference_characters.sum(),
                "document_matches": int(part[f"{kind}_document_em"].sum()),
                "schema_failures": int((~part[f"{kind}_schema_valid"]).sum()),
                "semantically_invalid": int((~part[f"{kind}_semantically_valid"]).sum()),
                "mean_end_to_end_ms": part[f"{kind}_end_to_end_latency_ms"].mean(),
                "median_end_to_end_ms": part[f"{kind}_end_to_end_latency_ms"].median(),
                "p95_end_to_end_ms": part[f"{kind}_end_to_end_latency_ms"].quantile(0.95),
                "mean_inference_ms": part[f"{kind}_inference_latency_ms"].mean(),
            })
            for field, g in f.groupby("field"):
                per_field.append({"split": split, "group": group, "pipeline": kind, "field": field,
                                  "samples": len(g), "correct": int(g.exact_match.sum()),
                                  "field_em": g.exact_match.mean(),
                                  "cer": g.edit_distance.sum() / g.reference_characters.sum()})
    return pd.DataFrame(rows), pd.DataFrame(per_field)


def severity_curves(wide):
    template = wide.loc[wide.base_source == "template"]
    rows = []
    for split in SPLITS:
        part = template.loc[template.split == split]
        clean = part.loc[part.severity == 0]
        for family in FAMILIES:
            for severity in range(6):
                cell = clean if severity == 0 else part.loc[(part.degradation_family == family) & (part.severity == severity)]
                oracle = cell.donut_correct_fields > cell.ocr_correct_fields
                row = {"split": split, "family": family, "severity": severity, "observations": len(cell),
                       "field_samples": 7 * len(cell)}
                for name, choice in (("ocr", np.zeros(len(cell), bool)), ("donut", np.ones(len(cell), bool)),
                                     ("oracle", oracle.to_numpy())):
                    s = summarize_strategy(cell, choice)
                    row.update({f"{name}_correct_fields": s["correct_fields"], f"{name}_macro_field_em": s["macro_field_em"],
                                f"{name}_document_matches": s["document_matches"], f"{name}_mean_latency_ms": s["mean_latency_ms"]})
                row.update({p: int((cell.preference == p).sum()) for p in ("ocr_better", "tie", "donut_better")})
                row["donut_generated_tokens_mean"] = cell.donut_generated_tokens.mean()
                rows.append(row)
    return pd.DataFrame(rows)


def outcome_tables(wide, fields):
    rows = []
    for split, group, part in subsets(wide):
        row = {"split": split, "group": group, "observations": len(part)}
        row.update({f"document_{k}": int((part.outcome == k).sum())
                    for k in ("both_correct", "ocr_only", "donut_only", "both_wrong")})
        row.update({k: int((part.preference == k).sum()) for k in ("ocr_better", "tie", "donut_better")})
        f = fields.loc[fields.observation_id.isin(set(part.observation_id))]
        pair = f.pivot(index=["observation_id", "field"], columns="pipeline", values="exact_match").astype(bool)
        row.update({"field_both_correct": int((pair.ocr & pair.donut).sum()),
                    "field_ocr_only": int((pair.ocr & ~pair.donut).sum()),
                    "field_donut_only": int((~pair.ocr & pair.donut).sum()),
                    "field_both_wrong": int((~pair.ocr & ~pair.donut).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def capture_table(wide):
    photo = wide.loc[wide.group == "photo"]
    rows = []
    for (split, condition), cell in photo.groupby(["split", "capture_condition"]):
        rows.append({"split": split, "capture_condition": condition, "observations": len(cell),
                     "ocr_correct_fields": int(cell.ocr_correct_fields.sum()),
                     "donut_correct_fields": int(cell.donut_correct_fields.sum()),
                     "field_samples": 7 * len(cell),
                     **{p: int((cell.preference == p).sum()) for p in ("ocr_better", "tie", "donut_better")},
                     **{f"median_{f}": cell[f].median() for f in FEATURES}})
    return pd.DataFrame(rows)


def figures(wide, curves, outcomes, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.6), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        for split, style in (("validation", "-"), ("train", ":")):
            c = curves.loc[(curves.split == split) & (curves.family == family)]
            for name in ("ocr", "donut", "oracle"):
                ax.plot(c.severity, 100 * c[f"{name}_macro_field_em"], style, marker="o" if split == "validation" else None,
                        ms=3, color=COLORS[name], label=f"{name} ({split})")
        ax.set_title(family)
        ax.set_xlabel("severity (0 = clean)")
        ax.set_xticks(range(6))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Macro Field EM (%)")
    axes[-1].legend(fontsize=7, loc="lower left")
    fig.suptitle("Accuracy vs controlled degradation severity — validation solid (15 identities/point), training dotted (70, in-sample)")
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_severity.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    dev = wide
    data, labels = [], []
    for group in ("clean_template", "synthetic", "photo"):
        for kind in PIPELINES:
            data.append(dev.loc[dev.group == group, f"{kind}_end_to_end_latency_ms"])
            labels.append(f"{kind}\n{group.replace('_', ' ')}")
    box = axes[0].boxplot(data, tick_labels=labels, showfliers=True, flierprops={"ms": 2}, patch_artist=True)
    for patch, label in zip(box["boxes"], labels):
        patch.set_facecolor(COLORS[label.split()[0]])
        patch.set_alpha(0.35)
    axes[0].set_ylabel("end-to-end latency (ms)")
    axes[0].set_title("Measured request latency, train + validation (one request each)")
    axes[0].tick_params(axis="x", labelsize=7)
    axes[1].scatter(dev.donut_generated_tokens, dev.donut_end_to_end_latency_ms, s=4, alpha=0.4, color=COLORS["donut"])
    axes[1].set_xlabel("Donut generated tokens (prompt included)")
    axes[1].set_ylabel("Donut end-to-end latency (ms)")
    axes[1].set_title("Donut cost grows with output length")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "latency.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, split in zip(axes, SPLITS):
        r = outcomes.loc[(outcomes.split == split) & (outcomes.group == "controlled_template")].iloc[0]
        p = outcomes.loc[(outcomes.split == split) & (outcomes.group == "photo")].iloc[0]
        cells = np.array([[r.document_both_correct + p.document_both_correct, r.document_ocr_only + p.document_ocr_only],
                          [r.document_donut_only + p.document_donut_only, r.document_both_wrong + p.document_both_wrong]])
        ax.imshow(cells, cmap="Greens")
        for (i, j), v in np.ndenumerate(cells):
            ax.text(j, i, f"{v}\n{100 * v / cells.sum():.1f}%", ha="center", va="center")
        ax.set_xticks([0, 1], ["Donut doc correct", "Donut doc wrong"])
        ax.set_yticks([0, 1], ["OCR doc correct", "OCR doc wrong"])
        ax.set_title(f"{split}: {cells.sum()} observations")
    fig.suptitle("Document-level OCR vs Donut success matrix (all seven fields exact)")
    fig.tight_layout()
    fig.savefig(out / "success_matrix.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    val = curves.loc[curves.split == "validation"]
    for ax, column, title in ((axes[0], "ocr_better", "OCR gets more fields right"),
                              (axes[1], "donut_better", "Donut gets more fields right")):
        grid = val.pivot(index="family", columns="severity", values=column).loc[list(FAMILIES)]
        ax.imshow(grid.to_numpy(), cmap="Blues" if column == "ocr_better" else "Reds", vmin=0, vmax=15)
        for (i, j), v in np.ndenumerate(grid.to_numpy()):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=8)
        ax.set_xticks(range(6))
        ax.set_yticks(range(len(FAMILIES)), FAMILIES)
        ax.set_xlabel("severity")
        ax.set_title(f"{title} (of 15)")
    fig.suptitle("Where each pipeline wins — validation identities, per family and severity")
    fig.tight_layout()
    fig.savefig(out / "complementarity_by_severity.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    template = wide.loc[(wide.split == "validation") & (wide.base_source == "template")]
    clean = template.loc[template.severity == 0]
    for ax, feature in zip(axes, FEATURES):
        for family in FAMILIES:
            values = [clean[feature].median()] + [template.loc[(template.degradation_family == family)
                                                               & (template.severity == s), feature].median() for s in range(1, 6)]
            ax.plot(range(6), values, marker="o", ms=3, label=family)
        photo = wide.loc[(wide.split == "validation") & (wide.group == "photo"), feature]
        ax.axhspan(photo.quantile(0.25), photo.quantile(0.75), color="grey", alpha=0.2, label="photos IQR")
        ax.set_title(feature)
        ax.set_xlabel("severity")
        ax.set_xticks(range(6))
        if feature == "sharpness":
            ax.set_yscale("log")
    axes[-1].legend(fontsize=7)
    fig.suptitle("What a router can observe: median quality feature by family and severity (validation templates); grey band = validation photos")
    fig.tight_layout()
    fig.savefig(out / "quality_features.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "docs/figures/phase5")
    args = parser.parse_args()
    run = (args.run if args.run else latest_run()).resolve()
    checks = verify_run(run)
    observations = pd.DataFrame(read_jsonl(run / "observations.jsonl"))
    records = read_jsonl(run / "development_records.jsonl")
    assert len(observations) == 2700 and len(records) == 2 * 85 * 27
    assert {(r["observation_id"], r["pipeline"]) for r in records} == {
        (o, p) for o in observations.loc[observations.split.isin(SPLITS), "observation_id"] for p in PIPELINES}
    references = load_references()
    long, fields = score_records(observations, records, references)
    wide = widen(observations, long)
    parity = check_phase4_parity(wide, records)

    results = args.results
    (results / "analysis").mkdir(parents=True, exist_ok=True)
    wide.to_csv(results / "benchmark.csv", index=False)
    long.sort_values(["observation_id", "pipeline"]).to_csv(results / "pipeline_records.csv", index=False)
    fields.sort_values(["observation_id", "pipeline", "field"]).to_csv(results / "field_scores.csv", index=False)
    summary, per_field = fixed_summary(wide, fields)
    summary.to_csv(results / "analysis/fixed_pipelines.csv", index=False)
    per_field.to_csv(results / "analysis/per_field.csv", index=False)
    curves = severity_curves(wide)
    curves.to_csv(results / "analysis/severity_curves.csv", index=False)
    outcomes = outcome_tables(wide, fields)
    outcomes.to_csv(results / "analysis/outcome_matrix.csv", index=False)
    strategy_table(wide).to_csv(results / "analysis/strategies.csv", index=False)
    capture_table(wide).to_csv(results / "analysis/capture_conditions.csv", index=False)
    # Drift check: both halves of each pipeline's seeded order contain similar workloads.
    halves = long.assign(half=np.where(long.run_position < 1350, "first_half", "second_half"))
    latency_drift = {kind: part.groupby("half").end_to_end_latency_ms.median().to_dict()
                     for kind, part in halves.groupby("pipeline")}
    write_json(results / "sealed_test_commitment.json", {
        "benchmark_run": f"outputs/phase5_benchmark/{run.name}",
        "run_id": run.name,
        "sealed_records_sha256": checks["sealed"]["records_sha256"],
        "observations": checks["sealed"]["observations"], "rows": checks["sealed"]["rows"],
        "references_read": False, "scored": False,
        "unseal_condition": checks["sealed"]["unseal_condition"],
    })
    write_json(results / "analysis/build_checks.json", {
        "run_id": run.name, "development_records": len(records), "observations": len(wide),
        "phase4_parity": parity, "test_scored": False,
        "median_end_to_end_ms_by_run_half": latency_drift,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": 2026,
    })
    figures(wide, curves, outcomes, args.figures)
    print("BUILT from", run.name, "->", results)
    print(summary.loc[summary.group.isin(["controlled_template", "photo"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
