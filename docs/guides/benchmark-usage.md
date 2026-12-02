# Using the Phase 5 benchmark

The benchmark records what both frozen extraction paths did on every controlled
and real-capture observation. Phase 6 trains and compares routers from it. The
[experiment report](../experiments/degradation-benchmark.md) holds the measured
results; this guide explains how to read, rebuild, and extend the files.

## Files

| File | One row per | Use it for |
|---|---|---|
| [`results/benchmark.csv`](../../results/benchmark.csv) | observation (both pipelines side by side) | routing labels, oracle, router training/validation |
| [`results/pipeline_records.csv`](../../results/pipeline_records.csv) | observation × pipeline | the contract's [section 16](../../EXPERIMENT_DESIGN.md#16-benchmark-record-format) record, raw/normalized predictions |
| [`results/field_scores.csv`](../../results/field_scores.csv) | observation × pipeline × field | per-field errors, CER, failure inspection |
| [`results/analysis/`](../../results/analysis/) | summary tables | the numbers quoted in the report |
| [`results/sealed_test_commitment.json`](../../results/sealed_test_commitment.json) | — | the SHA-256 of the sealed test records |

All three tables cover **train and validation only**: 85 identities × 27
observations = **2,295 observations**, 4,590 pipeline records, and 32,130 field
scores. Test inference was run, but its records are sealed and unscored (see
[below](#the-sealed-test-split)).

```python
import pandas as pd

bench = pd.read_csv("results/benchmark.csv")
train = bench[bench.split == "train"]          # fit routers here
validation = bench[bench.split == "validation"]  # select thresholds/hyperparameters here
```

## Observations

Each identity contributes 27 observations, identified by
`{identity_key}/{base_source}/{family}/{severity}`:

| Observation | Count | `group` |
|---|---:|---|
| Clean canonical template, e.g. `alb_id/42/template/none/0` | 1 | `clean_template` |
| One degradation at severity 1–5, e.g. `alb_id/42/template/jpeg/3` | 25 | `synthetic` |
| Ground-truth-rectified photograph, `alb_id/42/photo/none/0` | 1 | `photo` |

Pixels are regenerated deterministically from the frozen
[degradation ladder](../../configs/controlled_degradations_v1.json);
`pixel_sha256` lets you check that a regenerated image is the evaluated one:

```python
from experiments.benchmark_data import load_bases, observation_plan, render, pixel_sha256
from kyc_router.degradation import load_degradation_config

config = load_degradation_config("configs/controlled_degradations_v1.json")
base = load_bases(("validation",), read_truth=False)[0]
item = observation_plan(base["identity_key"])[13]       # jpeg severity 3
image, metadata = render(base, item, config)
```

## Columns of `benchmark.csv`

**Identity and provenance:** `observation_id`, `identity_key`, `split`,
`sample_id`, `base_source` (`template`/`photo`), `group`, `pixel_sha256`.

**Benchmark-only metadata. Never give these to a deployed router:**
`degradation_family`, `exposure_direction`, `severity`, `parameter_values`,
`capture_device`, `capture_condition`. Capture fields are filled only for photos;
degradation fields are `none`/0 for clean templates and photos.

**Router-observable features**, computed from the evaluated canonical pixels by
[`quality.py`](../../src/kyc_router/quality.py) with the
[frozen thresholds](../../configs/quality_features_v1.json): `sharpness`,
`mean_brightness`, `contrast`, `dark_pixel_fraction`, `bright_pixel_fraction`,
plus `feature_latency_ms` (their CPU cost, measured once).

**Per pipeline** (`ocr_…` and `donut_…`):

| Column | Meaning |
|---|---|
| `{p}_correct_fields` | 0–7 required fields with normalized Exact Match |
| `{p}_field_accuracy` | `correct_fields / 7` |
| `{p}_em_{field}` | Exact Match for each of the seven fields |
| `{p}_document_em` | all seven fields correct |
| `{p}_schema_valid` | output had exactly the seven keys and parsed |
| `{p}_semantically_valid` | the shared validators accepted every field. This is not correctness |
| `{p}_edit_distance` | summed character edits; with `reference_characters` gives CER |
| `{p}_generated_tokens` | tokens generated (OCR: summed over seven calls; Donut: one sequence incl. prompt) |
| `{p}_inference_latency_ms`, `{p}_end_to_end_latency_ms` | one measured warm request, GPU-synchronized |

**Outcome labels**, all computed from correctness, so they are training targets or
diagnostics and never features:

| Column | Rule |
|---|---|
| `preference` | `donut_better`, `ocr_better`, or `tie` by correct-field count |
| `oracle_route` | `donut` if Donut has strictly more correct fields, else `ocr` ([contract 13.3](../../EXPERIMENT_DESIGN.md#133-offline-routing-label)) |
| `oracle_correct_fields` | the better of the two counts |
| `outcome` | document-level cell: `both_correct`, `ocr_only`, `donut_only`, `both_wrong` |

To evaluate any route choice exactly as the report does:

```python
from kyc_router.oracle import summarize_strategy

choose_donut = validation.sharpness < 50          # an example rule, not a frozen router
summarize_strategy(validation, choose_donut)       # Macro EM, Donut usage, latency, ...
```

## Rebuild or reproduce

The expensive step runs both models once over all 2,700 observations, about 35
minutes on the recorded GTX 1650:

```bash
PYTHONPATH=src .venv/bin/python -m experiments.calibrate_quality_features   # evidence only; thresholds are already frozen
PYTHONPATH=src .venv/bin/python -m experiments.run_benchmark                # inference; writes outputs/phase5_benchmark/<run>/
PYTHONPATH=src .venv/bin/python -m experiments.build_benchmark              # scoring, tables, figures (CPU, ~2 min)
PYTHONPATH=src .venv/bin/python -m experiments.verify_phase5                # audit
```

(`PYTHONPATH=src` is only needed when the editable install points at another
checkout, such as a Git worktree.) The run needs the local MIDV data and both
frozen checkpoints, as described in the [OCR](ocr-usage.md) and [Donut](donut-usage.md)
guides. A rerun is a **new named run**: it will not be byte-identical in latency,
and it must not overwrite the adopted run's tables without a new report.
`build_benchmark` is deterministic for a given run, and `verify_phase5` rebuilds
into a temporary directory and compares hashes with the tracked `results/`.

## The sealed test split

`run_benchmark` loaded the 15 test identities' **images and field geometry**, ran
both pipelines, and wrote their outputs to
`outputs/phase5_benchmark/<run>/sealed_test/records.jsonl`. It never read their
reference strings. Nothing scores, summarizes, or plots those records. The
file's SHA-256 is committed in
[`results/sealed_test_commitment.json`](../../results/sealed_test_commitment.json).

Do not open the sealed file while designing routers. The contract's procedure
([section 15](../../EXPERIMENT_DESIGN.md#15-experimental-procedure), steps 9–12)
is: fit routers on training rows, select on validation rows, freeze every
routing policy, then evaluate all strategies once on test. At that point the
unsealing step must:

1. verify the file still matches the committed hash;
2. read test references for the first time and score with the same
   `score_document` path used here;
3. report test results as one final evaluation, without retuning anything.

If anything is changed after the test is viewed, the contract requires logging
the change and keeping the earlier test result as exploratory.
[Sealed holdouts](../learning/benchmark-evidence.md#a-sealed-holdout-and-a-hash-commitment)
explains why.
