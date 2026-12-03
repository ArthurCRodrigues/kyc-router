"""E4: apply the preregistered shedding-limit selection rule to the validation runs.

    PYTHONPATH=src:. .venv/bin/python -m experiments.select_shedding [--policy sharpness]

Rule (configs/serving_experiments_v1.json, E4_shedding): among the validation
runs, choose the limit with the lowest p95 whose served Macro Field EM is at
most one point below the no-shedding run; ties go to the larger limit. Reads
results/serving/runs.csv (run experiments.analyze_serving first) and writes the
decision to results/serving/e4_selection.json. The test confirmation then runs
only the no-shedding setting and the chosen limit.

Sensitivity (added after the runs, does not change the rule): in the
no-shedding runs, VLM requests that queued longer than Modal's 150 s web
endpoint limit received a 303 redirect, which the gateway treats as a failure
and answers with OCR (fallback). The file therefore also records, per run, the
fallback count and the accuracy the frozen policy would have had on the same
cards had every VLM-routed card been answered by the VLM ("intended").
Needs the raw records in outputs/serving/.
"""

import argparse
import json

import pandas as pd

from kyc_router.routing import route

from .analyze_serving import request_rows
from .donut_workshop import ROOT


def sensitivity(policy_name: str) -> list[dict]:
    """Per E4 run: fallbacks, and the intended (no-timeout) accuracy of the frozen policy on the served cards."""
    policies = json.loads((ROOT / "configs/router_policies_v1.json").read_text())["pairs"]["v2_ocr_vlm"]["policies"]
    policy = {k: v for k, v in policies[policy_name].items() if k not in ("candidate", "meets_target_on_validation")}
    tables = [pd.read_csv(ROOT / "results/benchmark_v2.csv")]
    if (ROOT / "results/test/benchmark_test.csv").exists():
        tables.append(pd.read_csv(ROOT / "results/test/benchmark_test.csv"))
    bench = pd.concat(tables).set_index("observation_id")
    features = ["sharpness", "mean_brightness", "contrast", "dark_pixel_fraction", "bright_pixel_fraction"]
    out = []
    for session in ("e4-shedding", "e4-shedding-test"):
        for path in sorted((ROOT / "outputs/serving" / session).glob(f"{policy_name}-limit-*.jsonl")):
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            ok = pd.DataFrame(request_rows(session, path.stem, meta, path)).query("status == 200")
            ids = list(ok.observation_id)
            pipes = ["vlm" if route(policy, bench.loc[o, features].to_dict()) == "expensive" else "ocr" for o in ids]
            fallback = ok.events.fillna("").str.contains("fallback")
            out.append({"session": session, "run": path.stem, "cards": len(ids), "fallbacks": int(fallback.sum()),
                        "min_fallback_latency_ms": float(ok[fallback].latency_ms.min()) if fallback.any() else None,
                        "intended_vlm_share": sum(p == "vlm" for p in pipes) / len(ids),
                        "intended_policy_em": sum(bench.loc[o, f"{p}_correct_fields"] for o, p in zip(ids, pipes))
                        / (7 * len(ids)),
                        "always_ocr_em": float(bench.loc[ids, "ocr_correct_fields"].sum() / (7 * len(ids))),
                        "always_vlm_em": float(bench.loc[ids, "vlm_correct_fields"].sum() / (7 * len(ids)))})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="sharpness")
    args = parser.parse_args()
    runs = pd.read_csv(ROOT / "results/serving/runs.csv")
    runs = runs.loc[(runs.session == "e4-shedding") & runs.run.str.startswith(f"{args.policy}-limit-")].copy()
    runs["limit"] = runs.run.str.rsplit("-", n=1).str[1]
    assert set(runs.limit) == {"none", "1", "2", "4"}, sorted(runs.limit)
    base = runs.loc[runs.limit == "none"].iloc[0]
    floor = base.served_macro_field_em - 0.01
    eligible = runs.loc[runs.served_macro_field_em >= floor - 1e-12].copy()
    eligible["size"] = eligible.limit.map(lambda v: float("inf") if v == "none" else int(v))
    chosen = eligible.sort_values(["p95_ms", "size"], ascending=[True, False]).iloc[0]
    table = runs[["limit", "ok", "p50_ms", "p95_ms", "p99_ms", "expensive_share", "shed", "served_macro_field_em",
                  "served_scored"]].to_dict(orient="records")
    decision = {"policy": args.policy, "rule": "lowest p95 with served EM >= no-shedding - 1 point; ties to larger limit",
                "no_shedding_em": base.served_macro_field_em, "floor": floor, "chosen_limit": chosen.limit,
                "validation_runs": table, "sensitivity": sensitivity(args.policy)}
    (ROOT / "results/serving/e4_selection.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps({k: decision[k] for k in ("no_shedding_em", "floor", "chosen_limit")}))
    print(runs[["limit", "p50_ms", "p95_ms", "expensive_share", "shed", "served_macro_field_em"]].round(4).to_string())
    print(pd.DataFrame(decision["sensitivity"]).round(4).to_string())


if __name__ == "__main__":
    main()
