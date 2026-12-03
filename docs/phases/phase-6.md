# Phase 6 — Build the router

**Complete: 2026-12-03.** Routing policies for both pipeline pairs were fit
on train, selected on validation by a rule frozen before fitting, frozen by
hash, and only then evaluated once on the sealed test split.

## Result in one paragraph

On test, the **OCR-first cascade** is the best deployable policy for both
pairs. **v1 (OCR/Donut):** 96.47% Macro Field EM, beating Always OCR (95.59%)
and Always Donut (86.77%) with Donut on 8.4% of cards. **v2 (OCR/VLM):** 96.75%,
within the one-point target of Always VLM (97.50%), with the VLM on 8.4% of
cards and 6.5× lower mean pipeline latency (635 vs 4,143 ms). On validation,
however, the v2 cascade missed the target by 6 points; it passed on test because
test is easier for OCR and harder for the VLM. Feature-based trees for v2 were
biased toward OCR by in-sample training labels. Report:
[routing](../experiments/routing.md).

## Deliverables against the roadmap

| [Roadmap](../../PROJECT.md#phase-6--build-the-router) item | Delivered | Evidence |
|---|---|---|
| Always OCR / Always expensive baselines | both pairs, as frozen policies | [`router_policies_v1.json`](../../configs/router_policies_v1.json) |
| Simple threshold | sharpness percentile thresholds, both directions, 38 candidates per pair | [`validation_tradeoffs.csv`](../../results/routing/validation_tradeoffs.csv) |
| Learned router | CART trees, 32 hyperparameter combinations per pair, converted to JSON | [`fit_routers.py`](../../experiments/fit_routers.py), [`routing.py`](../../src/kyc_router/routing.py) |
| OCR-first cascade (contract 22.5) | both pairs, no parameters | same |
| Oracle comparison | per pair, on validation and test | [`results/test/strategies.csv`](../../results/test/strategies.csv) |
| Trade-off table/plot | validation plot and test table | [`docs/figures/phase6/`](../figures/phase6/), [report](../experiments/routing.md) |
| Done when: a policy compared against always-cheap, always-expensive, threshold, oracle | all, on validation and the one-time test | [report, test](../experiments/routing.md#test-the-frozen-policies-measured-once) |

## Decisions made in this phase

- **Selection rule frozen before fitting** in
  [`router_selection_v1.json`](../../configs/router_selection_v1.json): per
  family, the cheapest candidate within one point of the stronger fixed
  pipeline on validation.
- **Policies are JSON, not pickles.** The gateway evaluates them with
  `route()` and needs no scikit-learn at serving time.
- **One test evaluation.** `evaluate_test.py` refuses to run if the policy file
  hash differs from the one recorded at unseal. Nothing was refit afterwards,
  even though the test result shows what a better v2 tree would have needed.
- **The cascade is the recommended v2 policy** for serving: the smallest VLM
  share on both splits (8.1%, 8.4%), and the only policy that does not depend
  on image features learned from biased labels.

## Reusable source added

| Module | Public boundary | Tests |
|---|---|---|
| [`routing.py`](../../src/kyc_router/routing.py) | `validate_policy`, `route(policy, features, cheap_output_valid=…)`, `is_cascade`, `predict_expensive(policy, table)`, `tree_from_sklearn`, `summarize_route` | [`test_routing.py`](../../tests/test_routing.py) |

scikit-learn is used only by `fit_routers.py` (offline), not by the gateway.

## Learning material

| Document | Concepts |
|---|---|
| [Routing policies](../learning/routing-policies.md) | policies as frozen functions, threshold, CART trees and their hyperparameters, cheap-first cascade, fit/select/test, the one-point objective, oracle agreement, in-sample label bias, static versus load-aware routing |
| [Notebook 07](../../notebooks/07_vlm_and_routing.ipynb) | reading a frozen tree, routing one request, the test evaluation |

## Limitations

- **In-sample labels.** OCR was fine-tuned on train, so the "VLM is better"
  label is positive on 17.8% of training rows but 49.6% of validation rows.
  Out-of-fold labels would fix this; they were not computed.
- **Split disagreement.** The v2 cascade fails on validation and passes on
  test. Neither split alone (15 identities) is enough to trust a sub-point
  margin.
- **Unused headroom.** The test oracle is 1.8 points above Always VLM, from
  cards where the VLM invents a name that OCR reads correctly. Neither image
  features nor OCR's validity checks can see that.
- **Offline latency only.** Served latency is Phase 7.

## Handoff to Phase 7

The serving gateway loads policies from `router_policies_v1.json` unchanged.
Phase 7 serves pair v2 (`always_cheap`, `always_expensive`, `tree`,
`threshold`, `cascade`) on distributed nodes and measures what the offline
latency here cannot: network, queueing, and tails under load.
