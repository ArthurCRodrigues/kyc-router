"""Unseal the test split once and evaluate every frozen strategy (contract 15 steps 11-12, 22.7).

    PYTHONPATH=src:. .venv/bin/python -m experiments.evaluate_test

Preconditions checked before any test reference is read:
  * configs/router_policies_v1.json exists (all routing policies frozen);
  * the Phase 5 and VLM sealed files still match their committed SHA-256.
Then the unseal is recorded (time, hashes, policy hash) in
results/test/unseal_record.json, test references are read, the three pipelines'
sealed records are scored, and fixed, routed, and oracle strategies are
evaluated for both pairs with identity-bootstrap intervals.

Running it again re-scores the same frozen inputs and must reproduce the same
tables; it never changes a policy.
"""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from experiments.benchmark_data import DOCUMENT_TYPE, read_manifest
from kyc_router.evaluation import score_document
from kyc_router.oracle import identity_bootstrap
from kyc_router.quality import FEATURES
from kyc_router.routing import predict_expensive, summarize_route
from kyc_router.schema import RAW_TO_CANONICAL, REQUIRED_FIELDS
from .build_benchmark_v2 import score_vlm
from .donut_workshop import ROOT, read_json, sha, write_json

PHASE5_COMMITMENT = ROOT / "results/sealed_test_commitment.json"
VLM_COMMITMENT = ROOT / "results/vlm_sealed_test_commitment.json"
POLICIES = ROOT / "configs/router_policies_v1.json"
OUT = ROOT / "results/test"
REPLICATES = 2000


def load_test_references(*, authorized: bool) -> dict:
    """The only function in the project that reads test value strings."""
    if not authorized:
        raise PermissionError("Test references are read only by the recorded unseal step.")
    manifest = read_manifest()
    chosen = manifest.loc[manifest.split == "test"]
    meta = read_json(ROOT / f"data/raw/templates/annotations/{DOCUMENT_TYPE}.json")["_via_img_metadata"]
    by_name = {r["filename"]: r for r in meta.values()}
    references = {}
    for row in chosen.itertuples():
        regions = by_name[f"{row.sample_id}.jpg"]["regions"]
        references[row.identity_key] = {
            canonical: next(r for r in regions if r["region_attributes"].get("field_name") == raw)[
                "region_attributes"]["value"]
            for raw, canonical in RAW_TO_CANONICAL.items()}
    assert len(references) == 15
    return references


def columns_for(kind, records, references):
    rows = []
    for r in records:
        scored, document = score_document(references[r["identity_key"]], r["raw_fields"])
        hits = {f["field"]: bool(f["normalized_exact_match"]) for f in scored}
        rows.append({"observation_id": r["observation_id"], f"{kind}_correct_fields": sum(hits.values()),
                     f"{kind}_document_em": document["document_exact_match"],
                     f"{kind}_schema_valid": document["schema_is_valid"],
                     f"{kind}_semantically_valid": bool(r["validation"]["is_valid"]),
                     **{f"{kind}_em_{f}": hits[f] for f in REQUIRED_FIELDS},
                     f"{kind}_edit_distance": sum(f["edit_distance"] for f in scored),
                     f"{kind}_inference_latency_ms": r["inference_latency_ms"],
                     f"{kind}_end_to_end_latency_ms": r["end_to_end_latency_ms"],
                     "reference_characters": sum(f["reference_characters"] for f in scored),
                     f"{kind}_raw_prediction": json.dumps(r["raw_fields"], ensure_ascii=False, sort_keys=True)})
    return pd.DataFrame(rows).set_index("observation_id")


def subsets(table):
    yield "controlled_template", table.loc[table.base_source == "template"]
    yield "clean_template", table.loc[(table.base_source == "template") & (table.severity == 0)]
    yield "synthetic", table.loc[(table.base_source == "template") & (table.severity > 0)]
    yield "photo", table.loc[table.base_source == "photo"]
    yield "all", table


def main():
    policies = read_json(POLICIES)
    commitments = {}
    phase5_c, vlm_c = read_json(PHASE5_COMMITMENT), read_json(VLM_COMMITMENT)
    expected = {
        "phase5": (ROOT / phase5_c["benchmark_run"] / "sealed_test/records.jsonl", phase5_c["sealed_records_sha256"]),
        "vlm": (ROOT / vlm_c["vlm_benchmark_run"] / vlm_c["sealed_file"], vlm_c["sha256"]),
    }
    for name, (sealed, committed) in expected.items():
        actual = sha(sealed)
        if actual != committed:
            raise RuntimeError(f"{name} sealed file changed: {actual} != {committed}")
        commitments[name] = {"file": str(sealed.relative_to(ROOT)), "sha256": actual}
    OUT.mkdir(parents=True, exist_ok=True)
    record_path = OUT / "unseal_record.json"
    record = read_json(record_path) if record_path.exists() else {
        "first_unsealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "router_policies_sha256": sha(POLICIES), "sealed_files": commitments,
        "rule": "Policies were frozen before this record existed; nothing below may change them."}
    if record["router_policies_sha256"] != sha(POLICIES):
        raise RuntimeError("Router policies changed after the test split was unsealed.")
    write_json(record_path, record)

    references = load_test_references(authorized=True)
    observations = {o["observation_id"]: o for o in map(json.loads, (
        ROOT / read_json(PHASE5_COMMITMENT)["benchmark_run"] / "observations.jsonl").open())}
    phase5 = [json.loads(l) for l in (ROOT / commitments["phase5"]["file"]).open()]
    vlm = [json.loads(l) for l in (ROOT / commitments["vlm"]["file"]).open()]
    assert len(phase5) == 810 and len(vlm) == 405
    base = pd.DataFrame([{k: observations[i][k] for k in (
        "observation_id", "identity_key", "split", "base_source", "capture_condition", "degradation_family",
        "exposure_direction", "severity", *FEATURES)} for i in sorted({r["observation_id"] for r in vlm})])
    table = base.set_index("observation_id")
    for kind in ("ocr", "donut"):
        part = columns_for(kind, [r for r in phase5 if r["pipeline"] == kind], references)
        table = table.join(part.drop(columns=[] if kind == "ocr" else ["reference_characters"]))
    vlm_cols, vlm_fields = score_vlm(vlm, references)
    table = table.join(vlm_cols.set_index("observation_id"))
    table = table.reset_index().sort_values("observation_id")
    assert len(table) == 405 and table.vlm_correct_fields.notna().all() and table.donut_correct_fields.notna().all()
    table.to_csv(OUT / "benchmark_test.csv", index=False)

    rows = []
    for pair, spec in policies["pairs"].items():
        cheap, costly = spec["cheap"], spec["expensive"]
        strategies = {name: p for name, p in spec["policies"].items()}
        for group, part in subsets(table):
            def choice(name, t):
                if name == "oracle":
                    return (t[f"{costly}_correct_fields"] > t[f"{cheap}_correct_fields"]).to_numpy()
                return predict_expensive(strategies[name], t, cheap=cheap)

            for name in [*strategies, "oracle"]:
                cascade = name != "oracle" and strategies[name]["kind"] == "cascade"
                s = summarize_route(part, choice(name, part), cheap=cheap, costly=costly, cascade=cascade)
                low, high = identity_bootstrap(part, lambda t, n=name, c=cascade: summarize_route(
                    t, choice(n, t), cheap=cheap, costly=costly, cascade=c)["macro_field_em"], replicates=REPLICATES)
                rows.append({"pair": pair, "group": group, "strategy": name,
                             "policy": "oracle (not deployable)" if name == "oracle" else strategies[name]["candidate"],
                             **s, "macro_field_em_ci_low": low, "macro_field_em_ci_high": high})
    result = pd.DataFrame(rows)
    # Contract 13.5: the target floor is one point below the stronger fixed pipeline *on test*.
    targets = []
    for (pair, group), part in result.groupby(["pair", "group"]):
        fixed = part.loc[part.strategy.isin(["always_cheap", "always_expensive"])]
        stronger = fixed.loc[fixed.macro_field_em.idxmax()]
        floor = stronger.macro_field_em - 0.01
        for index in part.index:
            targets.append((index, stronger.strategy, floor, result.at[index, "macro_field_em"] >= floor - 1e-12))
    for index, stronger, floor, meets in targets:
        result.loc[index, ["stronger_fixed", "target_floor", "meets_target"]] = [stronger, floor, meets]
    result.to_csv(OUT / "strategies.csv", index=False)
    for pair in policies["pairs"]:
        part = result.loc[(result.pair == pair) & (result.group == "all")]
        print(pair)
        for r in part.itertuples():
            print(f"  {r.strategy:18s} EM {100 * r.macro_field_em:6.2f} [{100 * r.macro_field_em_ci_low:5.2f},"
                  f" {100 * r.macro_field_em_ci_high:5.2f}]  expensive {100 * r.expensive_usage:5.1f}%"
                  f"  mean {r.mean_latency_ms:7.0f} ms  meets_target={r.meets_target}")


if __name__ == "__main__":
    main()
