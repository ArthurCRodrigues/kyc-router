"""Phase 8: final comparisons, ablations, regimes, and a failure gallery.

    PYTHONPATH=src:. .venv/bin/python -m experiments.final_analysis

Everything here is analysis *after* the one-time test evaluation
(results/test/unseal_record.json). No policy in configs/router_policies_v1.json
is changed or reselected. The ablation routers below are fit and selected with
the same frozen rule (configs/router_selection_v1.json) on non-test data and
reported on test **as ablations**, never as replacements for the frozen result.

Writes:
    results/final/main_comparison.csv  test accuracy/usage/latency of every frozen strategy,
                                       joined with served Phase 7 numbers when they exist
    results/final/ablations.csv        v2 routers without sharpness, and with honest (validation) labels
    results/final/regimes.csv          accuracy and VLM usage per degradation regime, test and validation
    results/final/failure_onset.csv    per family: first severity that costs a pipeline > 5 points vs its clean EM
    docs/figures/phase8/regimes.png, failure_gallery.png
"""

import json

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

from kyc_router.degradation import load_degradation_config
from kyc_router.evaluation import score_document
from kyc_router.quality import FEATURES
from kyc_router.routing import predict_expensive, summarize_route, tree_from_sklearn
from .benchmark_data import load_bases, observation_plan, render
from .donut_workshop import ROOT, read_json
from .evaluate_test import load_test_references

matplotlib.use("Agg")

OUT = ROOT / "results/final"
FIGURES = ROOT / "docs/figures/phase8"
SELECTION = read_json(ROOT / "configs/router_selection_v1.json")
POLICIES = read_json(ROOT / "configs/router_policies_v1.json")["pairs"]
FIELDS = ["document_number", "surname", "given_names", "date_of_birth", "expiry_date", "nationality", "sex"]
REGIMES = [("clean", lambda t: (t.base_source == "template") & (t.severity == 0)),
           ("mild (1-2)", lambda t: (t.base_source == "template") & t.severity.between(1, 2)),
           ("moderate (3-4)", lambda t: (t.base_source == "template") & t.severity.between(3, 4)),
           ("severe (5)", lambda t: (t.base_source == "template") & (t.severity == 5)),
           ("photo", lambda t: t.base_source == "photo")]


def tables():
    dev = pd.read_csv(ROOT / "results/benchmark_v2.csv", keep_default_na=False, na_values=[""])
    test = pd.read_csv(ROOT / "results/test/benchmark_test.csv", keep_default_na=False, na_values=[""])
    return dev.loc[dev.split == "train"], dev.loc[dev.split == "validation"], test


def route(policy, table, cheap="ocr", costly="vlm"):
    return summarize_route(table, predict_expensive(policy, table, cheap=cheap), cheap=cheap, costly=costly,
                           cascade=policy["kind"] == "cascade")


def oracle(table, cheap="ocr", costly="vlm"):
    use = (table[f"{costly}_correct_fields"] > table[f"{cheap}_correct_fields"]).to_numpy()
    return summarize_route(table, use, cheap=cheap, costly=costly)


def main_comparison():
    test = pd.read_csv(ROOT / "results/test/strategies.csv")
    test = test.loc[test.group == "all", ["pair", "strategy", "policy", "macro_field_em", "macro_field_em_ci_low",
                                          "macro_field_em_ci_high", "document_em", "expensive_usage",
                                          "mean_latency_ms", "p95_latency_ms", "meets_target"]]
    served = ROOT / "results/serving/runs.csv"
    if served.exists():
        runs = pd.read_csv(served)
        runs = runs.loc[runs.session == "e3-concurrency"].copy()
        runs["strategy"] = runs.run.str.rsplit("-c", n=1).str[0]
        wide = runs.pivot_table(index="strategy", columns="concurrency",
                                values=["p50_ms", "p99_ms", "throughput_rps", "usd_per_1000_requests",
                                        "served_macro_field_em", "expensive_share"])
        wide.columns = [f"served_{name}_c{int(c)}" for name, c in wide.columns]
        wide = wide.reset_index()
        wide["pair"] = "v2_ocr_vlm"
        test = test.merge(wide, on=["pair", "strategy"], how="left")
    return test


def fit_tree_candidates(fit_rows, features, *, cheap="ocr", costly="vlm"):
    label = (fit_rows[f"{costly}_correct_fields"] > fit_rows[f"{cheap}_correct_fields"]).astype(int)
    grid = SELECTION["tree"]
    for depth in grid["max_depth"]:
        for leaf in grid["min_samples_leaf"]:
            for weight in grid["class_weight"]:
                model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, class_weight=weight,
                                               random_state=SELECTION["seed"])
                model.fit(fit_rows[list(features)], label)
                yield f"tree_d{depth}_l{leaf}_{weight or 'none'}", (depth, leaf, weight), \
                    tree_from_sklearn(model, list(features))


def pick(scores, floor):
    """The frozen selection rule: cheapest candidate within one point, else the most accurate."""
    scores = pd.DataFrame(scores)
    ok = scores.loc[scores.em >= floor - 1e-12]
    if len(ok):
        return ok.sort_values(["usage", "em", "name"], ascending=[True, False, True]).iloc[0], True
    return scores.sort_values(["em", "usage", "name"], ascending=[False, True, True]).iloc[0], False


def ablations(train, val, test):
    rows = []

    def report(name, how, policy, chosen, met):
        for split, table in (("validation", val), ("test", test)):
            s = route(policy, table)
            rows.append({"ablation": name, "how": how, "candidate": chosen, "meets_rule_on_selection_data": met,
                         "split": split, "macro_field_em": s["macro_field_em"], "correct_fields": s["correct_fields"],
                         "expensive_usage": s["expensive_usage"], "mean_latency_ms": s["mean_latency_ms"]})

    floor = route({"kind": "always", "route": "expensive"}, val)["macro_field_em"] - 0.01
    frozen = POLICIES["v2_ocr_vlm"]["policies"]["tree"]
    report("frozen tree (all five features)", "train labels, selected on validation", frozen,
           frozen["candidate"], frozen["meets_target_on_validation"])

    # 1. Without blur information: the same procedure, sharpness removed.
    no_sharp = [f for f in FEATURES if f != "sharpness"]
    scores, policies = [], {}
    for name, _, policy in fit_tree_candidates(train, no_sharp):
        s = route(policy, val)
        scores.append({"name": name, "em": s["macro_field_em"], "usage": s["expensive_usage"]})
        policies[name] = policy
    best, met = pick(scores, floor)
    report("tree without sharpness", "train labels, selected on validation", policies[best["name"]],
           best["name"], met)

    # 2. Honest labels: OCR never saw validation identities, so validation labels are unbiased.
    #    Fit on validation; choose hyperparameters by identity-grouped 5-fold CV inside validation.
    folds = list(GroupKFold(n_splits=5).split(val, groups=val.identity_key))
    scores = []
    for name, params, _ in fit_tree_candidates(val, FEATURES):
        predictions = []
        for fit_index, held_index in folds:
            fit, held = val.iloc[fit_index], val.iloc[held_index]
            policy = next(p for n, _, p in fit_tree_candidates(fit, FEATURES) if n == name)
            predictions.append((held, predict_expensive(policy, held, cheap="ocr")))
        held = pd.concat([h for h, _ in predictions])
        use = np.concatenate([u for _, u in predictions])
        s = summarize_route(held, use, cheap="ocr", costly="vlm")
        scores.append({"name": name, "em": s["macro_field_em"], "usage": s["expensive_usage"]})
    best, met = pick(scores, floor)
    policy = next(p for n, _, p in fit_tree_candidates(val, FEATURES) if n == best["name"])
    report("tree on honest labels", "validation labels, identity-grouped 5-fold CV", policy, best["name"], met)
    # Its validation row above is in-sample (fit on validation); replace it with the cross-validated estimate.
    cv = rows[-2]
    assert cv["split"] == "validation"
    cv.update({"split": "validation (5-fold CV)", "macro_field_em": best["em"], "expensive_usage": best["usage"],
               "correct_fields": None, "mean_latency_ms": None})

    for split, table in (("validation", val), ("test", test)):
        for name in ("always_cheap", "always_expensive", "cascade"):
            s = route(POLICIES["v2_ocr_vlm"]["policies"][name], table)
            rows.append({"ablation": f"reference: {name}", "how": "frozen", "candidate": name,
                         "meets_rule_on_selection_data": None, "split": split, "macro_field_em": s["macro_field_em"],
                         "correct_fields": s["correct_fields"], "expensive_usage": s["expensive_usage"],
                         "mean_latency_ms": s["mean_latency_ms"]})
    return pd.DataFrame(rows)


def regimes(val, test):
    rows = []
    v2 = POLICIES["v2_ocr_vlm"]["policies"]
    for split, table in (("validation", val), ("test", test)):
        for regime, mask in REGIMES:
            part = table.loc[mask(table)]
            row = {"split": split, "regime": regime, "observations": len(part), "field_samples": 7 * len(part)}
            for pipeline in ("ocr", "donut", "vlm"):
                row[f"{pipeline}_em"] = part[f"{pipeline}_correct_fields"].sum() / (7 * len(part))
            for name in ("cascade", "tree"):
                s = route(v2[name], part)
                row[f"{name}_em"], row[f"{name}_vlm_usage"] = s["macro_field_em"], s["expensive_usage"]
            s = oracle(part)
            row["oracle_em"], row["oracle_vlm_usage"] = s["macro_field_em"], s["expensive_usage"]
            row["oracle_gain_over_vlm"] = row["oracle_em"] - row["vlm_em"]
            rows.append(row)
    return pd.DataFrame(rows)


def failure_onset(val, test):
    rows = []
    for split, table in (("validation", val), ("test", test)):
        synthetic = table.loc[table.base_source == "template"]
        for family in sorted(set(synthetic.degradation_family) - {"none"}):
            part = synthetic.loc[(synthetic.degradation_family == family) | (synthetic.severity == 0)]
            for pipeline in ("ocr", "donut", "vlm"):
                em = part.groupby("severity")[f"{pipeline}_correct_fields"].sum() / (7 * part.groupby("severity").size())
                broken = em[(em.index > 0) & (em < em[0] - 0.05)]
                rows.append({"split": split, "family": family, "pipeline": pipeline, "clean_em": em[0],
                             "first_severity_5_points_below_clean": int(broken.index.min()) if len(broken) else "never",
                             "em_at_severity_5": em.get(5)})
    return pd.DataFrame(rows)


def figure_regimes(data):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, (split, part) in zip(axes, data.groupby("split", sort=False)):
        x = np.arange(len(part))
        for i, (col, label) in enumerate([("ocr_em", "Always OCR"), ("vlm_em", "Always VLM"),
                                          ("cascade_em", "cascade"), ("oracle_em", "oracle")]):
            ax.bar(x + (i - 1.5) * 0.2, 100 * part[col], 0.2, label=label)
        for xi, usage in zip(x, part.cascade_vlm_usage):
            ax.annotate(f"{100 * usage:.0f}%", (xi + 0.1, 70.5), ha="center", fontsize=7)
        ax.set_xticks(x, part.regime, fontsize=8)
        ax.set_ylim(70, 101)
        ax.set_title(f"{split}: Macro Field EM per regime (labels: cascade VLM share)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Macro Field EM (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "regimes.png", dpi=130)
    plt.close(fig)


def predictions(split, observation_id, test, pipeline_records):
    """Raw OCR and VLM fields for one observation."""
    if split == "test":
        row = test.loc[test.observation_id == observation_id].iloc[0]
        return json.loads(row.ocr_raw_prediction), json.loads(row.vlm_raw_prediction)
    dev = pd.read_csv(ROOT / "results/benchmark_v2.csv", usecols=["observation_id", "vlm_raw_prediction"])
    ocr = pipeline_records.loc[(pipeline_records.observation_id == observation_id)
                               & (pipeline_records.pipeline == "ocr")].iloc[0]
    vlm = dev.loc[dev.observation_id == observation_id].iloc[0]
    return json.loads(ocr.raw_prediction), json.loads(vlm.vlm_raw_prediction)


def gallery_cases(val, test):
    """One representative case per failure type; the rule for each is written next to it."""
    cases = []
    blur = val.loc[(val.degradation_family == "blur") & (val.severity == 5)]
    gap = blur.vlm_correct_fields - blur.ocr_correct_fields
    cases.append(("validation", blur.loc[gap.idxmax()].observation_id,
                  "OCR fails, VLM reads it (largest VLM-minus-OCR gap at blur 5)"))
    clean = test.loc[(test.identity_key == "alb_id/71") & (test.severity == 0) & (test.base_source == "template")]
    cases.append(("test", clean.iloc[0].observation_id,
                  "VLM writes Cyrillic letters into a Latin surname (26 of 27 views wrong)"))
    trap = test.loc[test.ocr_semantically_valid.astype(bool)
                    & (test.vlm_correct_fields > test.ocr_correct_fields)]
    trap = trap.assign(gap=trap.vlm_correct_fields - trap.ocr_correct_fields).sort_values(
        ["gap", "observation_id"], ascending=[False, True])
    cases.append(("test", trap.iloc[0].observation_id,
                  "cascade keeps a valid-looking but wrong OCR answer (largest gap)"))
    both = test.assign(total=test.ocr_correct_fields + test.vlm_correct_fields).sort_values(
        ["total", "observation_id"])
    cases.append(("test", both.iloc[0].observation_id, "both pipelines fail (fewest correct fields combined)"))
    photo = test.loc[test.base_source == "photo"]
    photo = photo.assign(gap=photo.ocr_correct_fields - photo.vlm_correct_fields).sort_values(
        ["gap", "observation_id"], ascending=[False, True])
    cases.append(("test", photo.iloc[0].observation_id, "real photo where OCR beats the VLM (largest gap)"))
    return cases


def figure_gallery(val, test):
    cases = gallery_cases(val, test)
    degradation = load_degradation_config(ROOT / "configs/controlled_degradations_v1.json")
    test_truth = load_test_references(authorized=(ROOT / "results/test/unseal_record.json").exists())
    bases = {b["identity_key"]: b for b in load_bases(["validation"], read_truth=True)}
    bases.update({b["identity_key"]: b for b in load_bases(["test"], read_truth=False)})
    records = pd.read_csv(ROOT / "results/pipeline_records.csv", usecols=["observation_id", "pipeline", "raw_prediction"])
    fig, axes = plt.subplots(len(cases), 2, figsize=(14, 3.1 * len(cases)), gridspec_kw={"width_ratios": [1, 1.25]})
    rows = []
    for (split, observation_id, why), (image_ax, text_ax) in zip(cases, axes):
        identity = observation_id.rsplit("/", 3)[0]
        item = next(i for i in observation_plan(identity) if i["observation_id"] == observation_id)
        image, _ = render(bases[identity], item, degradation)
        truth = test_truth[identity] if split == "test" else bases[identity]["truth_raw"]
        ocr, vlm = predictions(split, observation_id, test, records)
        image_ax.imshow(image)
        image_ax.set_axis_off()
        image_ax.set_title(f"{observation_id} ({split})", fontsize=8)
        ocr_scored, _ = score_document(truth, ocr)
        vlm_scored, _ = score_document(truth, vlm)
        lines = [why, "", f"{'field':15s} {'truth':22s} {'OCR':22s} VLM"]
        for o, v in zip(ocr_scored, vlm_scored):
            if not (o["normalized_exact_match"] and v["normalized_exact_match"]):
                mark = lambda f: "✓" if f["normalized_exact_match"] else "✗"
                lines.append(f"{o['field']:15s} {o['normalized_ground_truth'][:21]:22s} "
                             f"{mark(o)} {(o['normalized_prediction'] or '∅')[:19]:20s} "
                             f"{mark(v)} {(v['normalized_prediction'] or '∅')[:20]}")
        lines.append("")
        lines.append(f"correct fields: OCR {sum(o['normalized_exact_match'] for o in ocr_scored)}/7, "
                     f"VLM {sum(v['normalized_exact_match'] for v in vlm_scored)}/7")
        text_ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
        text_ax.set_axis_off()
        rows.append({"split": split, "observation_id": observation_id, "case": why})
    fig.tight_layout()
    fig.savefig(FIGURES / "failure_gallery.png", dpi=120)
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    train, val, test = tables()
    main_comparison().to_csv(OUT / "main_comparison.csv", index=False)
    ablation = ablations(train, val, test)
    ablation.to_csv(OUT / "ablations.csv", index=False)
    regime = regimes(val, test)
    regime.to_csv(OUT / "regimes.csv", index=False)
    figure_regimes(regime)
    failure_onset(val, test).to_csv(OUT / "failure_onset.csv", index=False)
    figure_gallery(val, test).to_csv(OUT / "failure_gallery_cases.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(ablation.round(4).to_string())
        print(regime.round(4).to_string())


if __name__ == "__main__":
    main()
