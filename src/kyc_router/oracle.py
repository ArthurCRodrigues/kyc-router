"""Offline routing labels, the oracle, and route-strategy summaries.

These functions read *benchmark outcomes*. They are evaluation tools, never
router inputs: the label and the oracle use correctness that is unknown when a
deployed router must decide (EXPERIMENT_DESIGN.md sections 11.3, 13.3, 13.4).

The paired benchmark table has one row per observation and, for each pipeline
``p`` in ``ocr``/``donut``, the columns ``{p}_correct_fields``,
``{p}_em_{field}``, ``{p}_edit_distance``, ``{p}_document_em``, and
``{p}_end_to_end_latency_ms``, plus shared ``reference_characters``.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from .schema import REQUIRED_FIELDS

PIPELINES = ("ocr", "donut")


def oracle_route(ocr_correct: int, donut_correct: int) -> str:
    """Contract label: Donut only when it gets strictly more fields right."""
    return "donut" if donut_correct > ocr_correct else "ocr"


def preference(ocr_correct: int, donut_correct: int) -> str:
    if donut_correct > ocr_correct:
        return "donut_better"
    if ocr_correct > donut_correct:
        return "ocr_better"
    return "tie"


def outcome_category(ocr_document_em: bool, donut_document_em: bool) -> str:
    """Document-level outcome matrix cell (contract section 11.1)."""
    return {(True, True): "both_correct", (True, False): "ocr_only",
            (False, True): "donut_only", (False, False): "both_wrong"}[(bool(ocr_document_em), bool(donut_document_em))]


def summarize_strategy(
    paired: pd.DataFrame,
    choose_donut,
    *,
    fields: Sequence[str] = REQUIRED_FIELDS,
) -> dict:
    """Score the outputs a route choice would have returned.

    ``choose_donut`` is one boolean per row. Fixed strategies are all-False or
    all-True; the oracle is ``donut_correct_fields > ocr_correct_fields``.
    Latency is the chosen pipeline's measured end-to-end time; it excludes any
    feature or router cost, which a deployable router must add.
    """
    if paired.empty:
        raise ValueError("Cannot summarize an empty table.")
    donut = np.asarray(choose_donut, dtype=bool)
    if donut.shape != (len(paired),):
        raise ValueError("choose_donut must contain one boolean per row.")

    def pick(column):
        return np.where(donut, paired[f"donut_{column}"].to_numpy(), paired[f"ocr_{column}"].to_numpy())

    per_field = {f: float(pick(f"em_{f}").astype(bool).mean()) for f in fields}
    correct = pick("correct_fields").astype(int)
    oracle = (paired["donut_correct_fields"] > paired["ocr_correct_fields"]).to_numpy()
    latency = pick("end_to_end_latency_ms").astype(float)
    edits = int(pick("edit_distance").sum())
    characters = int(paired["reference_characters"].sum())
    return {
        "observations": len(paired),
        "field_samples": len(paired) * len(fields),
        "correct_fields": int(correct.sum()),
        "macro_field_em": float(np.mean(list(per_field.values()))),
        **{f"em_{f}": v for f, v in per_field.items()},
        "edit_distance": edits,
        "reference_characters": characters,
        "cer": edits / characters,
        "document_matches": int(pick("document_em").astype(bool).sum()),
        "document_em": float(pick("document_em").astype(bool).mean()),
        "donut_routed": int(donut.sum()),
        "donut_usage": float(donut.mean()),
        "mean_latency_ms": float(latency.mean()),
        "median_latency_ms": float(np.median(latency)),
        "zero_correct": int((correct == 0).sum()),
        "zero_correct_rate": float((correct == 0).mean()),
        "oracle_agreement": float((donut == oracle).mean()),
    }


def identity_bootstrap(
    table: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    group: str = "identity_key",
    replicates: int = 2000,
    seed: int = 2026,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval from resampling whole identities with replacement.

    Rows from one identity (its template ladder and photo) share a name, a
    number, and a layout instance, so they are not independent. Resampling the
    identity keeps that correlation inside each replicate.
    """
    if replicates < 1 or not 0 < level < 1:
        raise ValueError("replicates must be positive and level in (0, 1).")
    keys = table[group].unique()
    positions = {k: np.flatnonzero(table[group].to_numpy() == k) for k in keys}
    rng = np.random.default_rng(seed)
    values = np.empty(replicates)
    for i in range(replicates):
        sample = rng.choice(keys, size=len(keys), replace=True)
        values[i] = statistic(table.iloc[np.concatenate([positions[k] for k in sample])])
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
