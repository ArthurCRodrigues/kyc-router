# Routing policies: thresholds, trees, cascades, and the selection objective

Phase 6 turns the Phase 5 question "could a router help?" into frozen policies
that decide, request by request, whether to run the cheap pipeline (OCR) or an
expensive one (Donut in pair v1, the VLM in pair v2). This note explains every
policy family the project uses, how they are fit and selected without touching
the test split, and how to read their trade-offs.

Rules: [contract §13–15](../../EXPERIMENT_DESIGN.md#13-routing-task-and-optimization-objective) and
[§22.5](../../EXPERIMENT_DESIGN.md#225-routing-under-v2).
Configuration: [`configs/router_selection_v1.json`](../../configs/router_selection_v1.json)
(the rules) and [`configs/router_policies_v1.json`](../../configs/router_policies_v1.json)
(the frozen result).
Implementation: [`src/kyc_router/routing.py`](../../src/kyc_router/routing.py).
Execution: [`experiments/fit_routers.py`](../../experiments/fit_routers.py),
[`experiments/evaluate_test.py`](../../experiments/evaluate_test.py), and the
[routing report](../experiments/routing.md).
Prerequisite: [the oracle and routing labels](oracles-and-complementarity.md).

## A policy is a small, frozen function

**What it is.** A routing policy maps what the system can observe about a
request *before* paying for a pipeline to a route: `cheap` or `expensive`.
Here the observable inputs are the five quality features of
[quality_v1](image-quality-features.md) (sharpness, brightness, contrast, dark
and bright fractions). Reference values, degradation labels, and pipeline
outcomes are not observable at request time, so a policy may not use them.

**How the project uses it.** Every policy is a JSON object, so the gateway
node can apply it without scikit-learn, pandas, or a model file:

```json
{"kind": "threshold", "feature": "sharpness", "threshold": 2920.64, "expensive_when": "below"}
```

This is the frozen v2 threshold policy: any card whose sharpness is at or below
2,920.64 (the 90th percentile of training sharpness) goes to the VLM.
`route(policy, features)` evaluates one request; `predict_expensive(policy, table)`
evaluates a whole benchmark table offline. Both run the same code, which is
why offline evaluation and the served gateway cannot drift apart.

**What can go wrong.** A policy that silently reads a column such as
`degradation_family` would look excellent offline and be impossible to deploy.
`validate_policy` only accepts the five feature names.

## The four families

### Fixed policies

`always_cheap` and `always_expensive` are the baselines every router must beat.
A router that is no better than the stronger fixed pipeline, or that costs more
than always running it, has no reason to exist.

### One-feature threshold

**What it is.** Compare one feature with one number:
`expensive if sharpness <= t` (or `>= t`). It is the simplest learnable router
and easy to explain to a reviewer: "blurry cards go to the expensive reader".

**How it is fit.** The candidates for `t` are percentiles of *training*
sharpness (1st, 2nd, 5th … 99th), in both directions. Using percentiles keeps
the candidate list small and data-scaled; choosing among them happens on
validation.

**What can go wrong.** Sharpness falls for blur *and* for darkness (a darker
image has weaker edges), so a sharpness threshold also catches some exposure
failures. That is fine for routing but means "sharpness" should not be read
as a pure blur detector.

### Decision tree

**What it is.** A tree asks a sequence of threshold questions, each on any
feature, and ends in a leaf that says `cheap` or `expensive`. scikit-learn's
CART algorithm grows it greedily: at each node it picks the feature and
threshold that best separate the training labels (lowest Gini impurity).

**The label.** A training row is labelled `expensive` only when the expensive
pipeline got *strictly more* required fields right than OCR; ties go to the
cheap path ([contract 13.3](../../EXPERIMENT_DESIGN.md#133-offline-routing-label)).

**Hyperparameters.**

| Parameter | Effect |
|---|---|
| `max_depth` 1–4 | how many questions in a row; depth 1 is a single threshold on the best feature |
| `min_samples_leaf` 5–40 | a leaf must cover this many training rows, which stops it from memorizing single cards |
| `class_weight` `null` / `balanced` | `balanced` up-weights the rarer label, trading more expensive calls for fewer missed rescues |

All 32 combinations are fit on train with seed 2026 and scored on validation.
`tree_from_sklearn` then converts the chosen tree into nested JSON
(`left` when `feature <= threshold`, scikit-learn's convention).

**What can go wrong.** Train has only 70 identities. A deep tree can carve out
leaves that match a few identities' quirks. Validation selection and
`min_samples_leaf` guard against this; the sealed test measures what is left.

**In-sample labels: the trap this project fell into.** OCR and Donut were
fine-tuned on the training identities, so on training rows they are better
than they will ever be on new people: OCR gets 96.98% of training fields right
but only 90.83% on validation. The label "the VLM gets strictly more fields
right" is therefore true on only 17.8% of training rows but on 49.6% of
validation rows. A tree fit to those labels learns that the VLM is rarely
needed, and no tree reached the accuracy target on validation. The fix is not
to tune on validation; it is to know that labels derived from in-sample
predictions are biased (out-of-fold predictions would be the standard
remedy) and to report the failure. See the [routing report](../experiments/routing.md).

### Cheap-first cascade

**What it is.** Run OCR on every request. If its output fails schema or
semantic validation (for example an impossible date or a malformed document
number), escalate to the expensive pipeline (the VLM in pair v2, Donut in pair
v1) and return its answer. Contract 22.5 introduced it for v2; it was fit and
frozen for both pairs so the two pairs can be compared on equal terms.

**Why it is different.** The other families decide *before* any pipeline runs.
A cascade decides *after* the cheap one, using a signal no image feature
provides: whether the cheap output is self-consistent. It therefore has no
parameters to fit.

**The cost.** Escalated requests pay OCR latency *plus* VLM latency. A cascade
also cannot catch a valid-looking but wrong OCR answer, for example a misread
surname that is still a plausible name.

## Fit on train, select on validation, measure once on test

```text
train (70 identities)  ->  fit tree splits, threshold candidates
validation (15)        ->  choose one candidate per family (the objective below)
test (15, sealed)      ->  evaluate the frozen choices once
```

Choosing on the same rows used for fitting rewards memorization (in-sample
optimism; see [benchmark evidence](benchmark-evidence.md)). Choosing on test
would turn the final check into another round of tuning. `evaluate_test.py`
refuses to run unless the frozen policy file matches the hash it recorded when
it unsealed test.

## The selection objective: accuracy first, then cost

**What it is.** Within each family:

1. Keep candidates whose validation Macro Field EM is at most **one point**
   below the stronger fixed pipeline.
2. Among those, choose the one that sends the fewest requests to the
   expensive path.
3. If none qualifies, choose the most accurate.

**Why.** "Most accurate" alone would usually pick `always_expensive`, and
"cheapest" alone would pick `always_cheap`. The one-point tolerance is fixed
in advance, so the rule cannot be bent after seeing which router wins.

**How to read a trade-off plot.** Expensive usage is on the x-axis and Macro
Field EM on the y-axis. The fixed policies sit at x = 0 and x = 1. A useful
router sits *up and to the left* of `always_expensive`: nearly the same
accuracy for much less expensive work.

## Oracle agreement is not the target

`oracle_agreement` is the share of rows where a policy chose the same route as
the oracle label. It helps diagnose a policy but is not the objective. A
policy can disagree with the oracle on rows where both pipelines are equally
right (ties) and lose nothing, or agree on most rows and still miss the few
that carry the gain.

## Static policy versus load-aware serving

The policies above ignore load. In the served system ([distributed
serving](distributed-serving.md)) the gateway can also *shed* work: when the
expensive pool already has `expensive_max_outstanding` requests in flight, a
request the policy sent there is answered by the cheap pool instead. Shedding
trades accuracy for tail latency under bursts. It is a serving setting, not a
fitted policy, and the [serving report](../experiments/distributed-serving.md)
measures it separately.

## Where to see it

- The rule file and frozen policies are in [`configs/`](../../configs/).
- The validation trade-off table and plot are
  [`results/routing/validation_tradeoffs.csv`](../../results/routing/validation_tradeoffs.csv)
  and [`docs/figures/phase6/`](../figures/phase6/).
- The test evaluation is in [`results/test/`](../../results/test/).
- The tests for `route`, the cascade, and tree conversion are in
  [`tests/test_routing.py`](../../tests/test_routing.py).

External reference: scikit-learn's [decision tree user
guide](https://scikit-learn.org/stable/modules/tree.html) explains CART, Gini
impurity, and the `min_samples_leaf` and `class_weight` parameters.
