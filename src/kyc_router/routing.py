"""Deployable routing policies and pair-generic offline route scoring.

A *policy* decides, per request, whether to use the cheap or the expensive
pipeline. Policies are plain JSON-serializable dictionaries, so a gateway can
run a frozen decision tree without scikit-learn:

    {"kind": "always", "route": "cheap"}
    {"kind": "threshold", "feature": "sharpness", "threshold": 210.0, "expensive_when": "below"}
    {"kind": "tree", "root": {"feature": "contrast", "threshold": 41.2,
                              "left": {"route": "cheap"}, "right": {...}}}
    {"kind": "cascade", "escalate_when": "cheap_output_invalid"}

Inputs are limited to what contract section 11.2 / 22.5 allow: the five
quality_v1 features and, for a cascade only, the cheap pipeline's own runtime
validation result. Correctness never enters a policy.

``summarize_route`` scores any route choice from measured benchmark outcomes
for an arbitrary (cheap, expensive) pair; columns follow the Phase 5 pattern
``{pipeline}_correct_fields``, ``{pipeline}_em_{field}``, and so on.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .quality import FEATURES
from .schema import REQUIRED_FIELDS

ROUTES = ("cheap", "expensive")


def validate_policy(policy: Mapping) -> None:
    kind = policy.get("kind")
    if kind == "always":
        if policy["route"] not in ROUTES:
            raise ValueError("always: route must be cheap or expensive.")
    elif kind == "threshold":
        if policy["feature"] not in FEATURES or policy["expensive_when"] not in ("below", "above"):
            raise ValueError("threshold: unknown feature or direction.")
        float(policy["threshold"])
    elif kind == "tree":
        _validate_node(policy["root"])
    elif kind == "cascade":
        if policy["escalate_when"] != "cheap_output_invalid":
            raise ValueError("cascade: unsupported escalation rule.")
    else:
        raise ValueError(f"Unknown policy kind: {kind!r}")


def _validate_node(node: Mapping) -> None:
    if "route" in node:
        if node["route"] not in ROUTES:
            raise ValueError("Tree leaf must route cheap or expensive.")
        return
    if node["feature"] not in FEATURES:
        raise ValueError(f"Tree uses a forbidden input: {node['feature']!r}")
    float(node["threshold"])
    _validate_node(node["left"])
    _validate_node(node["right"])


def route(policy: Mapping, features: Mapping, *, cheap_output_valid: bool | None = None) -> str:
    """One request's decision. A cascade needs the cheap output's validity."""
    kind = policy["kind"]
    if kind == "always":
        return policy["route"]
    if kind == "threshold":
        value = float(features[policy["feature"]])
        below = value <= float(policy["threshold"])
        return "expensive" if below == (policy["expensive_when"] == "below") else "cheap"
    if kind == "tree":
        node = policy["root"]
        while "route" not in node:
            # scikit-learn convention: left when feature <= threshold.
            node = node["left"] if float(features[node["feature"]]) <= float(node["threshold"]) else node["right"]
        return node["route"]
    if kind == "cascade":
        if cheap_output_valid is None:
            raise ValueError("A cascade decides only after the cheap pipeline has run.")
        return "cheap" if cheap_output_valid else "expensive"
    raise ValueError(f"Unknown policy kind: {kind!r}")


def is_cascade(policy: Mapping) -> bool:
    return policy["kind"] == "cascade"


def predict_expensive(policy: Mapping, table: pd.DataFrame, *, cheap: str = "ocr") -> np.ndarray:
    """Vectorized offline decisions: True where the policy picks the expensive path."""
    if policy["kind"] == "cascade":
        return ~table[f"{cheap}_semantically_valid"].astype(bool).to_numpy()
    rows = table[list(FEATURES)].to_dict("records")
    return np.array([route(policy, r) == "expensive" for r in rows], dtype=bool)


def tree_from_sklearn(model, feature_names: Sequence[str], *, expensive_class=1) -> dict:
    """Convert a fitted DecisionTreeClassifier into the JSON policy format."""
    tree = model.tree_
    classes = list(model.classes_)

    def node(i):
        if tree.children_left[i] == tree.children_right[i]:
            winner = classes[int(np.argmax(tree.value[i][0]))]
            return {"route": "expensive" if winner == expensive_class else "cheap",
                    "samples": int(tree.n_node_samples[i])}
        return {"feature": feature_names[tree.feature[i]], "threshold": float(tree.threshold[i]),
                "left": node(tree.children_left[i]), "right": node(tree.children_right[i])}

    return {"kind": "tree", "root": node(0)}


def summarize_route(
    table: pd.DataFrame,
    expensive,
    *,
    cheap: str,
    costly: str,
    cascade: bool = False,
    fields: Sequence[str] = REQUIRED_FIELDS,
) -> dict:
    """Score the outputs a route choice would return, for any pipeline pair.

    ``expensive`` holds one boolean per row. With ``cascade=True`` the cheap
    pipeline ran on every row first, so escalated rows pay both latencies.
    Latency excludes feature/router cost; the serving phase measures that.
    """
    if table.empty:
        raise ValueError("Cannot summarize an empty table.")
    use = np.asarray(expensive, dtype=bool)
    if use.shape != (len(table),):
        raise ValueError("expensive must contain one boolean per row.")

    def pick(column):
        return np.where(use, table[f"{costly}_{column}"].to_numpy(), table[f"{cheap}_{column}"].to_numpy())

    per_field = {f: float(pick(f"em_{f}").astype(bool).mean()) for f in fields}
    correct = pick("correct_fields").astype(int)
    oracle = (table[f"{costly}_correct_fields"] > table[f"{cheap}_correct_fields"]).to_numpy()
    latency = pick("end_to_end_latency_ms").astype(float)
    if cascade:
        latency = np.where(use, latency + table[f"{cheap}_end_to_end_latency_ms"].to_numpy(), latency)
    edits = int(pick("edit_distance").sum())
    characters = int(table["reference_characters"].sum())
    return {
        "observations": len(table), "field_samples": len(table) * len(fields),
        "correct_fields": int(correct.sum()),
        "macro_field_em": float(np.mean(list(per_field.values()))),
        **{f"em_{f}": v for f, v in per_field.items()},
        "cer": edits / characters,
        "document_em": float(pick("document_em").astype(bool).mean()),
        "expensive_routed": int(use.sum()), "expensive_usage": float(use.mean()),
        "cheap_runs": int(len(table) if cascade else (~use).sum()),
        "mean_latency_ms": float(latency.mean()), "median_latency_ms": float(np.median(latency)),
        "p95_latency_ms": float(np.percentile(latency, 95)),
        "zero_correct": int((correct == 0).sum()),
        "oracle_agreement": float((use == oracle).mean()),
    }
