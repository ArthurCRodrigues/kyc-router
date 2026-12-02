# Phase 5 — Benchmark dataset delivery

**Complete: 2026-11-27.** Both frozen extraction paths were run on every
controlled and real-capture observation of all 100 identities. Train and validation
outcomes are scored, analyzed, and tracked for Phase 6. Test outcomes exist but
remain **sealed and unscored**, by the user's decision at the start of the phase,
so that routers are frozen before the one-time test evaluation the
[contract](../../EXPERIMENT_DESIGN.md#15-experimental-procedure) requires.
Engineering completion does not certify that a learner has worked through the
workshop's exercises.

## Result in one paragraph

On the 15 unseen validation identities (390 controlled template observations),
Always OCR scores **90.81%** Macro Field EM, Always Donut **88.64%**, and the
non-deployable oracle **95.79%** while sending **27.9%** of observations to Donut:
**+4.98 points** of headroom (identity-bootstrap 95% interval +2.09 to +8.17). The
pipelines are complementary, so routing research is worth continuing. But 83 of the
137 fields the oracle gains are persistent, content-driven disagreements present
on the clean card, which image-quality features cannot see. Training rows are
in-sample and reverse which pipeline looks stronger. Full evidence:
[degradation benchmark report](../experiments/degradation-benchmark.md).

## Deliverables against the roadmap

| [Roadmap](../../PROJECT.md) task | Delivered | Evidence |
|---|---|---|
| 1. Generate evaluation samples: clean + 5 families × severities 1–5, one at a time, parameters frozen before test | 27 observations per identity (25 synthetic + clean template + rectified photo) from the unchanged Phase 2 ladder, deterministic, pixel-hashed | [`benchmark_data.py`](../../experiments/benchmark_data.py), [`degradation.py`](../../src/kyc_router/degradation.py), [`benchmark_v1.json`](../../configs/benchmark_v1.json) |
| 2. Run both pipelines offline on every sample | 2,700 observations × 2 pipelines = 5,400 requests, one run, same pixels for both | run `20261127T113305588897Z`, [`run_benchmark.py`](../../experiments/run_benchmark.py) |
| 3. Record router-observable quality features | five features per observation plus their CPU cost; dark/bright thresholds frozen first from training photos only | [`quality.py`](../../src/kyc_router/quality.py), [calibration report](../experiments/quality-feature-calibration.md), [`quality_features_v1.json`](../../configs/quality_features_v1.json) |
| 4. Record pipeline outcomes | per observation × pipeline: raw/normalized predictions, per-field EM, counts, edits, schema/semantic validity, tokens, inference and end-to-end latency | [`results/pipeline_records.csv`](../../results/pipeline_records.csv), [`field_scores.csv`](../../results/field_scores.csv) |
| 5. Build the oracle | contract label (ties → OCR), oracle and strategy scoring, identity bootstrap | [`oracle.py`](../../src/kyc_router/oracle.py), [`strategies.csv`](../../results/analysis/strategies.csv) |
| 6. Analyze complementarity | outcome matrices (document/field), preference counts, per-family/severity wins, content-vs-damage decomposition, dominance check | [report](../experiments/degradation-benchmark.md#complementarity), [`outcome_matrix.csv`](../../results/analysis/outcome_matrix.csv) |
| In hand: `results/benchmark.csv` | one row per observation, both pipelines side by side, features, labels | [`results/benchmark.csv`](../../results/benchmark.csv), [usage guide](../guides/benchmark-usage.md) |
| In hand: plots | accuracy vs severity, latency vs model, OCR vs Donut success matrix; also where-each-wins and feature response | [`docs/figures/phase5/`](../figures/phase5/) |
| Done when: every test sample has comparable outcomes and the oracle is computable | all 405 test observations have both pipelines' outputs from the same run (sealed, hash committed); the oracle code is exercised on 2,295 development observations and unit-tested | [`sealed_test_commitment.json`](../../results/sealed_test_commitment.json) |

The "done when" clause is satisfied in the sense the contract permits: test outcomes
exist, are comparable, and can be scored by the same code. *Reporting* them is
deliberately deferred to the frozen evaluation after Phase 6.

## Decisions made in this phase

- **Seal test, but run it now.** Running test inference in the same process keeps it
  comparable. Not reading references, not scoring, and committing a SHA-256 keeps it
  untouched. Unsealing requires all Phase 6 routing policies to be frozen
  ([usage guide](../guides/benchmark-usage.md#the-sealed-test-split)).
- **Freeze `quality_v1` thresholds** (dark ≤ 33, bright ≥ 229) by a rule declared
  before any outcome existed: the 1st/99th percentiles of clean training photos.
  Absolute extremes would have measured printed ink, and outcome-tuned values would
  have leaked routing labels into features. This closes the contract's last
  open calibration item ([section 20](../../EXPERIMENT_DESIGN.md#20-remaining-calibration-work)).
- **Track benchmark tables in `results/`** (about 8 MB, train/validation only) so
  Phase 6 and the notebook work without models or data. Raw run records and test
  records stay in ignored `outputs/`.
- **No change to extraction source, configurations, normalization, or metrics.** The
  audit checks that every Phase 4 frozen `src/`/`configs/` file is byte-identical.
- **OCR confidence is not recorded.** The frozen pipeline does not expose it, and the
  contract defers confidence-aware routing ([11.4](../../EXPERIMENT_DESIGN.md#114-confidence-aware-routing)).

## Reusable source added

| Module | Public boundary | Tests |
|---|---|---|
| [`canonical.py`](../../src/kyc_router/canonical.py) | `canonical_template`, `canonical_photo` (BGR in, canonical RGB out). Byte-identical to the Phase 4 loader on 170/170 images | [`test_quality.py`](../../tests/test_quality.py) |
| [`degradation.py`](../../src/kyc_router/degradation.py) | `degrade(rgb, family, severity, config)` → image + contract metadata. Pixel-identical to notebook 3's BGR transforms | [`test_degradation.py`](../../tests/test_degradation.py) |
| [`quality.py`](../../src/kyc_router/quality.py) | `quality_features`, `timed_quality_features`, `load_feature_config`. Deployable router inputs | [`test_quality.py`](../../tests/test_quality.py) |
| [`oracle.py`](../../src/kyc_router/oracle.py) | `oracle_route`, `preference`, `outcome_category`, `summarize_strategy`, `identity_bootstrap`. Offline only | [`test_oracle.py`](../../tests/test_oracle.py) |

OpenCV moved into the package's core dependencies because canonicalization and
features run on the inference side. The [architecture](../architecture.md#phase-5-additions-benchmark-inputs-and-offline-routing-evaluation)
shows how these modules compose. **22 new tests**; the suite now has **74** tests, all
model- and data-free.

## Learning material

| Document | Concepts |
|---|---|
| [Image-quality features](../learning/image-quality-features.md) | observable vs privileged inputs, BT.601 grayscale, Laplacian-variance sharpness and its JPEG/exposure/photo pitfalls, brightness/contrast, histogram tails, percentile thresholds, feature cost, what features cannot see |
| [Complementarity and the oracle](../learning/oracles-and-complementarity.md) | outcome-relative difficulty, outcome matrix at field and document level, routing label and tie rule, oracle as upper bound and its pitfalls, dominance, measured results |
| [Trustworthy benchmark evidence](../learning/benchmark-evidence.md) | correlated rows and the identity (cluster) bootstrap, in-sample optimism (measured reversal), sealed holdouts and hash commitments, measure once and analyze many times |
| [Notebook 06](../../notebooks/06_benchmark_analysis.ipynb) | executed workshop: predict-first prompts, features per family, honest curves, train/validation gap, outcome matrix, oracle with interval, where each wins, content vs damage, photos, latency, exercises and reflection |

The notebook reads only tracked `results/`, so it runs in a fresh clone without GPU,
weights, or MIDV images. Phase 5 has one workshop notebook, so no separate workshop
plan was written.

## Verification

```bash
PYTHONPATH=src .venv/bin/python -m experiments.verify_phase5
```

The audit (record under `outputs/phase5_closure/`) checks that:

- all 18 sources/configs the benchmark run hashed are unchanged, and their copies are intact;
- every Phase 4 frozen `src/` and `configs/` file is byte-identical;
- the frozen thresholds equal the calibration run's proposal;
- the sealed test file matches its committed SHA-256;
- a rebuild from the run's raw records reproduces every tracked `results/` table
  byte for byte, and all five figures;
- notebook 06's code cells all executed without errors;
- all 74 unit tests pass;
- documentation links resolve, and `git diff --check` is clean.

Inside the run and build: 170/170 canonical inputs matched Phase 4 pixel hashes, and
60/60 clean validation raw outputs matched Phase 4's retained predictions. Every
development observation has exactly one record per pipeline. Latency drift between
run halves was under 4 ms.

The [Phase 4 audit script](../../experiments/verify_phase4.py) is a historical,
point-in-time check: it asserts exactly 52 unit tests, so it now fails on the test
count by design. It was not edited, per the rule that historical audits are not
rewritten. All Phase 4 hashes it relies on are re-checked by the Phase 5 audit.

## Limitations

- **Small honest sample:** 15 validation identities; per-severity points move by up
  to 7 fields with one identity; validation photos cover six of eight conditions.
- **Training rows are in-sample** and favor Donut (Donut better 315 vs OCR 52 on
  training controlled templates; 109 vs 109 on validation).
- **Content-driven complementarity** (61% of validation oracle gains) is outside what
  v1 image features can observe.
- **Synthetic-to-real gap:** real photos' features (median sharpness about 190–250)
  resemble mildly blurred templates. Only 85 development photos exist.
- **Mostly mild ladders:** only blur 4–5, downsampling 5, and overexposure 4–5 clearly
  damage either model. Some responses are non-monotone and were not investigated.
- **One latency sample per request**, sequential, one consumer GPU. No load or tail
  claims. One layout, mock data, ground-truth corners, known OCR geometry
  ([contract 19](../../EXPERIMENT_DESIGN.md#19-interpretation-boundaries)).

## Handoff to Phase 6

Phase 6 fits routers on `split == "train"` rows of
[`results/benchmark.csv`](../../results/benchmark.csv), selects thresholds and tree
depth on `split == "validation"` rows, scores every candidate with
`summarize_strategy`, and uses only the five feature columns as router inputs. Before
unsealing test, it must also:

1. freeze every routing policy, including Always OCR, Always Donut, the sharpness
   threshold, and the decision tree;
2. decide how to present the objective if OCR is both stronger and cheaper. On
   validation, Always OCR meets the contract's one-point target trivially
   ([report](../experiments/degradation-benchmark.md#a-consequence-for-the-v1-routing-objective)).
   Any change to the objective is a contract change;
3. add a scikit-learn dependency only when the decision tree is implemented. Phase 5
   added none.

Test remains sealed: SHA-256 `6c0d80e8f3b46e1ac375e199c757c75cc57426814b97833c01f4ab115f672cc4`.
