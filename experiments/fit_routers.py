"""Phase 6: fit, select, and freeze routing policies for both pipeline pairs.

    PYTHONPATH=src:. .venv/bin/python -m experiments.fit_routers

Pairs: v1 = (ocr cheap, donut expensive); v2 = (ocr cheap, vlm expensive).
Data: results/benchmark_v2.csv, train and validation rows only (test is sealed).

Procedure (contract 13 and 15; selection rule in configs/router_selection_v1.json):
  * always-cheap and always-expensive need no fitting;
  * the sharpness threshold has one parameter; candidates are training-row
    percentiles, and the value is selected on validation;
  * decision trees are fit on training rows to the contract label
    (expensive iff it gets strictly more fields right) and their depth,
    leaf size, and class weighting are selected on validation;
  * the OCR-first cascade (v2 permits it) has no parameters.
Within each router family the selected candidate is the one with the lowest
expensive-path usage whose validation Macro Field EM is at most one point below
the stronger fixed pipeline; if none qualifies, the most accurate one.

Writes configs/router_policies_v1.json (frozen) and results/routing/*.csv plus
docs/figures/phase6/*.png. Rerunning reproduces both byte for byte.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from kyc_router.quality import FEATURES
from kyc_router.routing import predict_expensive, summarize_route, tree_from_sklearn, validate_policy
from .donut_workshop import ROOT, read_json, write_json

SELECTION = read_json(ROOT / "configs/router_selection_v1.json")
PAIRS = {name: tuple(spec["pipelines"]) for name, spec in SELECTION["pairs"].items()}


def evaluate(policy, table, cheap, costly):
    use = predict_expensive(policy, table, cheap=cheap)
    return summarize_route(table, use, cheap=cheap, costly=costly, cascade=policy["kind"] == "cascade")


def candidates(train, cheap, costly):
    out = [("always_cheap", {"kind": "always", "route": "cheap"}),
           ("always_expensive", {"kind": "always", "route": "expensive"})]
    for q in SELECTION["threshold"]["training_percentiles"]:
        value = float(np.percentile(train["sharpness"], q))
        for direction in ("below", "above"):
            out.append((f"sharpness_{direction}_p{q}", {
                "kind": "threshold", "feature": "sharpness", "threshold": value, "expensive_when": direction}))
    label = (train[f"{costly}_correct_fields"] > train[f"{cheap}_correct_fields"]).astype(int)
    grid = SELECTION["tree"]
    for depth in grid["max_depth"]:
        for leaf in grid["min_samples_leaf"]:
            for weight in grid["class_weight"]:
                if label.nunique() < 2:
                    continue
                model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight=weight,
                                               random_state=SELECTION["seed"])
                model.fit(train[list(FEATURES)], label)
                policy = tree_from_sklearn(model, list(FEATURES))
                policy["fit"] = {"max_depth": depth, "min_samples_leaf": leaf, "class_weight": weight,
                                 "training_rows": int(len(train)), "positive_labels": int(label.sum())}
                out.append((f"tree_d{depth}_l{leaf}_{weight or 'none'}", policy))
    out.append(("cascade", {"kind": "cascade", "escalate_when": "cheap_output_invalid"}))
    return out


def family_of(name):
    return name.split("_")[0] if name.startswith(("sharpness", "tree")) else name


def select(rows, floor):
    chosen = {}
    for family, group in rows.groupby("family"):
        ok = group.loc[group.validation_macro_field_em >= floor - 1e-12]
        pick = (ok.sort_values(["validation_expensive_usage", "validation_macro_field_em", "candidate"],
                               ascending=[True, False, True]).iloc[0] if len(ok)
                else group.sort_values(["validation_macro_field_em", "validation_expensive_usage", "candidate"],
                                       ascending=[False, True, True]).iloc[0])
        chosen[family] = (pick.candidate, bool(len(ok)))
    return chosen


def main():
    wide = pd.read_csv(ROOT / "results/benchmark_v2.csv", keep_default_na=False, na_values=[""])
    assert set(wide.split) == {"train", "validation"}
    train, val = wide.loc[wide.split == "train"], wide.loc[wide.split == "validation"]
    out_dir = ROOT / "results/routing"
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = {"policy_version": "router_v1", "selection": "configs/router_selection_v1.json",
              "inputs": list(FEATURES), "pairs": {}}
    all_rows = []
    for pair, (cheap, costly) in PAIRS.items():
        fixed = {n: evaluate({"kind": "always", "route": r}, val, cheap, costly)["macro_field_em"]
                 for n, r in (("cheap", "cheap"), ("expensive", "expensive"))}
        stronger = max(fixed, key=fixed.get)
        floor = fixed[stronger] - SELECTION["objective"]["max_points_below_stronger_fixed"] / 100
        rows, policies = [], {}
        for name, policy in candidates(train, cheap, costly):
            validate_policy(policy)
            policies[name] = policy
            tr, va = evaluate(policy, train, cheap, costly), evaluate(policy, val, cheap, costly)
            rows.append({"pair": pair, "cheap": cheap, "expensive": costly, "candidate": name,
                         "family": family_of(name),
                         **{f"train_{k}": tr[k] for k in ("macro_field_em", "expensive_usage", "mean_latency_ms")},
                         **{f"validation_{k}": va[k] for k in (
                             "macro_field_em", "correct_fields", "field_samples", "expensive_usage",
                             "expensive_routed", "mean_latency_ms", "p95_latency_ms", "document_em",
                             "zero_correct", "oracle_agreement", "cer")},
                         "validation_floor": floor, "stronger_fixed": stronger})
        rows = pd.DataFrame(rows)
        chosen = select(rows, floor)
        rows["selected"] = rows.candidate.isin([c for c, _ in chosen.values()])
        all_rows.append(rows)
        frozen["pairs"][pair] = {
            "cheap": cheap, "expensive": costly, "stronger_fixed_on_validation": stronger,
            "validation_floor_macro_field_em": floor,
            "policies": {family: {"candidate": name, "meets_target_on_validation": met, **policies[name]}
                         for family, (name, met) in sorted(chosen.items())}}
    table = pd.concat(all_rows, ignore_index=True)
    table.to_csv(out_dir / "validation_tradeoffs.csv", index=False)
    write_json(ROOT / "configs/router_policies_v1.json", frozen)
    figure(table, ROOT / "docs/figures/phase6")
    for pair, spec in frozen["pairs"].items():
        print(pair, "floor", round(100 * spec["validation_floor_macro_field_em"], 2))
        for family, p in spec["policies"].items():
            row = table.loc[(table.pair == pair) & (table.candidate == p["candidate"])].iloc[0]
            print(f"  {family:16s} {p['candidate']:28s} EM {100 * row.validation_macro_field_em:6.2f}  "
                  f"expensive {100 * row.validation_expensive_usage:5.1f}%  mean {row.validation_mean_latency_ms:7.0f} ms"
                  f"  meets={p['meets_target_on_validation']}")


def figure(table, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    pairs = list(PAIRS)
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.5 * len(pairs), 4.6))
    for ax, pair in zip(np.atleast_1d(axes), pairs):
        part = table.loc[table.pair == pair]
        for family, marker in (("sharpness", "o"), ("tree", "s")):
            cell = part.loc[part.family == family]
            ax.scatter(100 * cell.validation_expensive_usage, 100 * cell.validation_macro_field_em,
                       marker=marker, alpha=0.35, label=f"{family} candidates")
        for family, marker in (("always_cheap", "D"), ("always_expensive", "D"), ("cascade", "*")):
            cell = part.loc[part.family == family]
            ax.scatter(100 * cell.validation_expensive_usage, 100 * cell.validation_macro_field_em,
                       marker=marker, s=120, label=family)
        sel = part.loc[part.selected]
        ax.scatter(100 * sel.validation_expensive_usage, 100 * sel.validation_macro_field_em, facecolors="none",
                   edgecolors="black", s=260, linewidths=1.5, label="selected")
        ax.axhline(100 * part.validation_floor.iloc[0], color="grey", linestyle="--", label="target floor")
        ax.set_xlabel(f"validation share routed to {part.expensive.iloc[0]} (%)")
        ax.set_ylabel("validation Macro Field EM (%)")
        ax.set_title(f"{pair}: accuracy vs expensive-path usage")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "validation_tradeoffs.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
