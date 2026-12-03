# Routing: fitting, selecting, and testing the frozen policies (Phase 6)

**Runs (2026-12-03):** `fit_routers.py` (train + validation, deterministic) and
one `evaluate_test.py` run, the single unseal of the test split at
2026-12-03T01:29:08Z.
**Scripts:** [`fit_routers.py`](../../experiments/fit_routers.py),
[`evaluate_test.py`](../../experiments/evaluate_test.py).
**Rules (frozen before fitting):** [`configs/router_selection_v1.json`](../../configs/router_selection_v1.json).
**Frozen result:** [`configs/router_policies_v1.json`](../../configs/router_policies_v1.json),
SHA-256 `db436d49…`, recorded in the [unseal record](../../results/test/unseal_record.json).
**Contract:** [§13–15](../../EXPERIMENT_DESIGN.md#13-routing-task-and-optimization-objective),
[§22.5](../../EXPERIMENT_DESIGN.md#225-routing-under-v2).
**Concepts:** [routing policies](../learning/routing-policies.md),
[oracles and complementarity](../learning/oracles-and-complementarity.md),
[image quality features](../learning/image-quality-features.md).
**Executed analysis:** [notebook 07](../../notebooks/07_vlm_and_routing.ipynb).

## Question

Can a policy that sees only five image-quality features (or, for the cascade,
OCR's own validity check) keep the accuracy of the stronger fixed pipeline
while calling the expensive pipeline less? Two pairs are tested:

| Pair | Cheap | Expensive | Stronger fixed on validation | Target floor (−1 point) |
|---|---|---|---|---:|
| v1 | OCR | Donut | Always OCR, 90.83% | 89.83% |
| v2 | OCR | VLM (`vlm_v1`) | Always VLM, 99.68% | 98.68% |

## Procedure

| Step | Data | What happens |
|---|---|---|
| Fit | train, 1,890 rows (70 identities) | threshold candidates = training sharpness percentiles 1…99, both directions (38); trees: depth 1–4 × leaf 5/10/20/40 × class weight none/balanced (32), seed 2026 |
| Label | train | `expensive` iff the expensive pipeline got strictly more fields right (ties go to cheap) |
| Select | validation, 405 rows (15 identities) | per family: the lowest expensive usage with Macro Field EM ≥ floor; if none qualifies, the most accurate |
| Freeze | — | five policies per pair written to `router_policies_v1.json`; the file hash is recorded |
| Test | test, 405 rows (15 identities), sealed | `evaluate_test.py` unseals both test record files once, checks their hashes and the policy hash, scores every frozen policy |

Latency for routed policies is computed offline from the per-observation
pipeline latencies of Phase 5 (OCR, Donut on the GTX 1650) and the VLM benchmark
(L4), plus the measured feature cost. A cascade request that escalates pays
both pipelines. Served latency is a different measurement; see
[distributed serving](distributed-serving.md).

## Validation: what was selected

![Validation trade-offs](../figures/phase6/validation_tradeoffs.png)

| Pair | Family | Selected candidate | Train EM | Validation EM (correct / 2,835) | Expensive usage | Mean ms | Meets floor |
|---|---|---|---:|---:|---:|---:|:---:|
| v1 | always cheap | — | 96.98% | 90.83% (2,575) | 0% | 294 | ✓ |
| v1 | always expensive | — | 98.35% | 88.68% (2,514) | 100% | 496 | ✗ |
| v1 | threshold | sharpness ≤ 2.98 (p1) | 97.04% | 90.69% (2,571) | 0.7% | 296 | ✓ |
| v1 | tree | depth 3, leaf 10, unweighted | 97.19% | 90.72% (2,572) | 1.0% | 296 | ✓ |
| v1 | cascade | — | 97.31% | **91.82%** (2,603) | 8.1% | 334 | ✓ |
| v2 | always cheap | — | 96.98% | 90.83% (2,575) | 0% | 294 | ✗ |
| v2 | always expensive | — | 99.35% | **99.68%** (2,826) | 100% | 4,119 | ✓ |
| v2 | threshold | sharpness ≤ 2,920.64 (p90) | 99.17% | 98.91% (2,804) | 89.9% | 3,724 | ✓ |
| v2 | tree | depth 2, leaf 10, balanced | 98.50% | 94.81% (2,688) | 32.6% | 1,540 | ✗ |
| v2 | cascade | — | 97.26% | 92.70% (2,628) | 8.1% | 629 | ✗ |

The full table of all 146 candidates is
[`validation_tradeoffs.csv`](../../results/routing/validation_tradeoffs.csv).
The frozen v2 tree is: sharpness ≤ 4.267 → VLM; otherwise mean brightness
≤ 189.2 → OCR, else VLM.

### Reading the validation result

- **v1:** the cascade is the only policy that *beats* Always OCR (+0.99
  points) by sending the 8% of cards where OCR's output fails validation to
  Donut. The threshold and tree routers learned "almost never call Donut",
  which matches Phase 5: no image feature locates Donut's wins.
- **v2:** only one learned router qualifies, and it saves just 10% of VLM
  calls. The tree and the cascade stay 4–7 points below the floor.

### Why the v2 trees under-route: in-sample labels

OCR was fine-tuned on the training identities, so its training accuracy
(96.98%) overstates its accuracy on new people (90.83%). The label "VLM gets
strictly more fields right" is therefore positive on **17.8%** of training rows
but **49.6%** of validation rows. A tree fit to the training labels learns a
world where OCR rarely needs help. Selection on validation cannot fix that: it
can only choose among trees that were all fit to the biased label, and none
reached 98.68%. The standard remedy is to derive labels from out-of-fold
predictions (the cheap model scoring identities it was not trained on). That
needs retraining OCR k times and was not done; it is recorded here as the main
methodological limitation of Phase 6
([learning note](../learning/routing-policies.md#decision-tree)).

## Test: the frozen policies, measured once

`evaluate_test.py`, 405 observations, 2,835 field samples. The target floor is
recomputed from the test performance of the stronger fixed pipeline (contract
13.5), so "meets" asks whether the policy is within one point of the best fixed
pipeline *on test*.

| Pair | Policy | Correct fields | Macro Field EM [95% CI] | Document EM | Expensive usage | Mean ms | p95 ms | Meets |
|---|---|---:|---|---:|---:|---:|---:|:---:|
| v1 | always cheap | 2,710 | 95.59% [94.22, 97.00] | 72.59% | 0% | 296 | 314 | ✓ |
| v1 | always expensive | 2,460 | 86.77% [81.44, 91.57] | 43.95% | 100% | 497 | 525 | ✗ |
| v1 | threshold | 2,703 | 95.34% | 72.59% | 1.0% | 298 | 317 | ✓ |
| v1 | tree | 2,701 | 95.27% | 72.35% | 1.2% | 298 | 319 | ✓ |
| v1 | **cascade** | **2,735** | **96.47%** [95.27, 97.64] | 79.01% | 8.4% | 337 | 774 | ✓ |
| v1 | *oracle (not deployable)* | *2,772* | *97.78%* | *86.17%* | *14.3%* | | | |
| v2 | always cheap | 2,710 | 95.59% | 72.59% | 0% | 296 | 314 | ✗ |
| v2 | always expensive | 2,764 | **97.50%** [95.45, 99.26] | 83.21% | 100% | 4,143 | 5,245 | ✓ |
| v2 | threshold | 2,758 | 97.28% | 81.73% | 90.4% | 3,758 | 5,203 | ✓ |
| v2 | tree | 2,743 | 96.75% | 79.26% | 30.1% | 1,455 | 4,080 | ✓ |
| v2 | **cascade** | **2,743** | **96.75%** [95.63, 97.88] | 79.51% | **8.4%** | **635** | 4,225 | ✓ |
| v2 | *oracle (not deployable)* | *2,816* | *99.33%* | *95.80%* | *23.9%* | | | |

Test floor: v1 94.59% (Always OCR − 1), v2 96.50% (Always VLM − 1). The table
is [`results/test/strategies.csv`](../../results/test/strategies.csv); per-family
rows are in the same file.

### Reading the test result

1. **The v1 cascade beats both of its pipelines on unseen identities**: 96.47%
   versus 95.59% (OCR) and 86.77% (Donut), with Donut on 8.4% of cards. It was
   also the best v1 policy on validation, so this is a prediction that held.
2. **The v2 cascade meets the target on test although it failed on
   validation.** It keeps 96.75% (0.75 points below Always VLM) while calling
   the VLM on 8.4% of cards, which cuts mean pipeline latency from 4,143 to
   635 ms (6.5×). This is *not* evidence that it should have been selected:
   the reason is that the test split is easier for OCR (95.59% versus 90.83%)
   and harder for the VLM (97.50% versus 99.68%; see the
   [VLM benchmark](vlm-benchmark.md#test-split-after-unseal)). The gap the
   cascade has to close shrank from 8.9 to 1.9 points.
3. **The v2 tree also meets the test target** for the same reason, at 30% VLM
   usage. The threshold router stays close to Always VLM in both accuracy and
   cost.
4. **No v2 policy beats Always VLM.** The oracle shows 1.8 points of
   headroom on test (versus 0.07 on validation), concentrated on cards where
   the VLM hallucinates a name OCR reads correctly. The image features cannot
   see that, and the cascade does not escalate valid-looking OCR output, so the
   headroom stays unused.

The honest summary: **with the policies frozen on validation, every learned v2
router met the test target, and the cascade did it at one-twelfth of the VLM
calls.** On validation, only the expensive threshold qualified. The
disagreement between the two splits is larger than any policy's margin, which
is the strongest limitation of this phase.

## Limitations

- **15 identities per held-out split.** Errors are identity-shaped (one test
  identity costs the VLM 26 fields), so split-to-split swings of several points
  are expected. Confidence intervals are clustered by identity for that reason.
- **In-sample labels** biased every fitted v2 router toward OCR (above).
- **Offline latency.** Mean and p95 here add pipeline latencies measured on
  different hardware (GTX 1650 for OCR and Donut, L4 for the VLM). They rank
  policies; they are not served latencies.
- **One test evaluation.** The test split was opened once, with the policy hash
  checked. Nothing in `router_policies_v1.json` was changed afterwards; any
  later policy would need a new, untouched split to be evaluated fairly.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.fit_routers     # reproduces configs/router_policies_v1.json byte for byte
PYTHONPATH=src:. .venv/bin/python -m experiments.evaluate_test   # refuses to run if the policy hash changed
```

## Decision

- The frozen policies are the ones served in Phase 7. The serving experiments
  use pair v2 and compare `always_cheap`, `always_expensive`, `tree`,
  `threshold` and `cascade` under load
  ([serving preregistration](../../configs/serving_experiments_v1.json)).
- The cascade is the policy to recommend for deployment of pair v2: it met the
  target on test, it is the simplest, and it is the only one whose expensive
  share stays small on both splits (8.1% and 8.4%).
- For pair v1, the cascade is the only policy that improved on Always OCR on
  both splits.
