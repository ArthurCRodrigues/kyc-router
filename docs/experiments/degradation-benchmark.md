# Degradation benchmark: where OCR and Donut each win

**Executed 2026-11-27, run `20261127T113305588897Z`.** Both frozen extraction
paths ran on **2,700 observations**: 100 identities × (1 clean template + 25
single-degradation variants + 1 rectified photo). Train and validation (**2,295
observations**) are scored here. Test (405 observations) ran in the same process,
but its references were never read and its records are **sealed** by hash.

**Headline (validation, 15 unseen identities, 390 controlled template observations):**

| Strategy | Correct fields / 2,730 | Macro Field EM (95% identity CI) | Donut usage | Mean end-to-end |
|---|---:|---:|---:|---:|
| Always OCR | 2,479 | **90.81%** (87.07–94.47) | 0% | 294 ms |
| Always Donut | 2,420 | 88.64% (84.91–92.27) | 100% | 496 ms |
| Oracle (not deployable) | 2,615 | **95.79%** (93.11–97.91) | **27.9%** (109/390) | 351 ms |

The oracle beats the stronger fixed pipeline by **+4.98 points** (identity-bootstrap
95% interval **+2.09 to +8.17**) while sending fewer than three in ten observations
to Donut. The two pipelines are genuinely complementary. Working hypothesis 1 of the
[contract](../../EXPERIMENT_DESIGN.md#2-research-question) is supported on
development data. Two qualifications decide what Phase 6 can expect:

1. **Most of the gain is content-driven, not damage-driven.** 83 of the 137 fields
   the oracle gains over OCR on validation are identity fields where Donut was
   *already* the only correct pipeline on the clean card. Four identities supply 106
   of the 136 net gained fields. Image-quality features cannot see "this surname is
   one OCR misreads".
2. **Training rows tell a different story.** On the 70 training identities, which both
   models were fine-tuned on, Donut is the stronger pipeline and OCR is rarely better
   (52 vs 315 observations). The routing label distribution flips between splits.

Concepts: [complementarity and the oracle](../learning/oracles-and-complementarity.md),
[image-quality features](../learning/image-quality-features.md),
[trustworthy benchmark evidence](../learning/benchmark-evidence.md). Walk-through:
[notebook 06](../../notebooks/06_benchmark_analysis.ipynb). Columns and reuse:
[benchmark usage](../guides/benchmark-usage.md).

## Question and comparison

How do the two frozen pipelines behave across clean, controlled-degraded, and
real-capture inputs? Where does each one succeed when the other fails? How much
accuracy could a perfect two-route selector gain, at what Donut usage and latency?
This is the Phase 5 deliverable in the [roadmap](../../PROJECT.md). Routers
themselves are Phase 6.

## Data, split boundary, and sealing

- `alb_id` from MIDV-2020, the unchanged identity [split manifest](../../splits/alb_id_v1.csv)
  (seed 2026): **70 train / 15 validation / 15 test** identities. Every derivative
  inherits its identity's split.
- Per identity, 27 observations ([plan](../../experiments/benchmark_data.py)):
  the clean canonical template; blur, downsampling, JPEG, underexposure, and
  overexposure at severities 1–5 from the [frozen ladder](../../configs/controlled_degradations_v1.json),
  one at a time; and the ground-truth-rectified photograph with its published
  capture device and condition.
- Canonical inputs are **byte-identical** to Phase 4's: the new
  [`canonical.py`](../../src/kyc_router/canonical.py) reproduced 170/170
  train/validation image hashes from the Phase 4 loader before the run. Clean
  validation observations reproduced **60/60** retained Phase 4 raw outputs (30 per
  pipeline) from run `20261015T124404754152Z`.
- **Test:** images and field geometry were loaded so both pipelines could run under
  identical conditions. Reference strings were not read, and nothing was scored or
  printed. Sealed file SHA-256
  `6c0d80e8f3b46e1ac375e199c757c75cc57426814b97833c01f4ab115f672cc4`
  (405 observations, 810 records), committed in
  [`results/sealed_test_commitment.json`](../../results/sealed_test_commitment.json).
  It may be opened only after Phase 6 freezes its routers
  ([contract 15](../../EXPERIMENT_DESIGN.md#15-experimental-procedure)).

## Models, configuration, procedure

| Item | Value |
|---|---|
| OCR | `ocr_v1` ([manifest](../../configs/ocr_pipeline_v1.json)), fine-tuned TrOCR-small, seven crop calls |
| Donut | `donut_v1` ([manifest](../../configs/donut_pipeline_v1.json)), epoch-10 whole-image model |
| Features | `quality_v1` ([config](../../configs/quality_features_v1.json)), dark ≤ 33 / bright ≥ 229, [calibrated](quality-feature-calibration.md) before this run |
| Policy | [`benchmark_v1.json`](../../configs/benchmark_v1.json) |
| Scoring | unchanged shared `score_document` (normalization `v1`) |
| Routing label | Donut iff strictly more correct fields; ties → OCR ([13.3](../../EXPERIMENT_DESIGN.md#133-offline-routing-label)) |

[`run_benchmark.py`](../../experiments/run_benchmark.py) rendered every observation
deterministically, stored its pixel hash and five quality features (timed
separately), then ran **OCR over all 2,700 in one seeded permutation, then Donut over
the same permutation**. One pipeline was resident at a time, after 3 clean template
and 3 photo warm-ups from training identities. It stored raw outputs, tokens, and
latencies without scoring. [`build_benchmark.py`](../../experiments/build_benchmark.py)
then verified run hashes, scored train/validation, and wrote the tables and figures.
Intervals resample whole identities, 2,000 replicates, seed 2026.

## Fixed pipelines

**Controlled templates** (clean + 25 variants; Macro Field EM, correct/samples,
CER, complete documents):

| Split | Pipeline | Correct fields | Macro EM | CER (edits/chars) | Documents | Structural failures |
|---|---|---:|---:|---:|---:|---:|
| validation | OCR | 2,479 / 2,730 | **90.81%** | 444/23,686 = 1.87% | 191/390 | 0 |
| validation | Donut | 2,420 / 2,730 | 88.64% | 1,121/23,686 = 4.73% | 203/390 | 13 |
| train | OCR | 12,355 / 12,740 | 96.98% | 821/108,602 = 0.76% | 1,470/1,820 | 0 |
| train | Donut | 12,524 / 12,740 | **98.30%** | 1,492/108,602 = 1.37% | 1,738/1,820 | 22 |

**Real photographs** (one per identity, reported separately):

| Split | OCR | Donut | Oracle (Donut share) |
|---|---:|---:|---:|
| validation | 96/105 (91.43%) | 94/105 (89.52%) | 102/105 (97.14%), 4/15 |
| train | 476/490 (97.14%) | 488/490 (99.59%) | 490/490 (100%), 12/70 |

Clean validation templates and photos together give OCR 194/210 and Donut 193/210,
exactly the [Phase 4 comparison](ocr-donut-comparison.md).

Donut gets more *complete documents* on validation templates (203 vs 191) but fewer
fields, and its CER is 2.5× OCR's. When Donut fails, it can fail completely: all **35
zero-correct outputs across both splits are Donut structural failures** (a sequence
that does not parse into the schema), all on controlled templates. 32 are at
severity 5 of blur, overexposure, or downsampling. The three exceptions are milder:
`alb_id/10` blur level 4, `alb_id/12` JPEG level 1, and `alb_id/56` underexposure
level 4. OCR never returned zero correct fields.

Per field on validation templates, OCR leads on every field except `surname`
(289 Donut vs 270 OCR of 390). Donut's deficit is largest on `document_number`
(334 vs 355) and `sex` (374 vs 390). Full table:
[`per_field.csv`](../../results/analysis/per_field.csv).

## Accuracy versus severity

![Macro Field EM versus severity for each family; validation solid, training dotted](../figures/phase5/accuracy_vs_severity.png)

Validation, correct fields out of 105 per point (15 identities × 7). Severity 0 is the
shared clean template:

| Family | OCR 0→5 | Donut 0→5 | Pattern |
|---|---|---|---|
| blur | 98, 99, 96, 97, 92, **79** | 99, 98, 98, 93, 84, **71** | both fall from level 3; Donut falls faster |
| downsampling | 98, 96, 97, 95, 97, 97 | 99, 97, 95, 97, 95, **80** | OCR is flat; Donut breaks at 0.23 scale |
| JPEG | 98, 97, 97, 92, 96, 95 | 99, **91**, 98, 99, 99, 97 | small, *non-monotone* changes for both |
| underexposure | 98, 98, 99, 98, 99, 97 | 99, 98, 99, 100, **91**, 97 | nearly harmless; one Donut structural failure at 4 |
| overexposure | 98, 98, 95, 90, **89**, 96 | 99, 99, 99, 99, 95, **52** | OCR dips mid-ladder; Donut collapses at factor 2.2 |

Three lessons:

- **The ladders are mostly mild for these models.** Only blur 4–5, downsampling 5,
  and overexposure 4–5 clearly damage either path. Phase 2 calibrated "clearly
  damaging" visually, before either model was adapted.
- **Responses are not monotone.** Donut at JPEG level 1 (91) is worse than at level 4
  (99). OCR at overexposure 5 (96) recovers from level 4 (89). Each point has only 15
  identities, so a single identity's structural failure moves it by up to 7 fields.
  The causes were not investigated, and no claim of a mechanism is made.
- **Training curves are nearly flat at 100%** (dotted). That is in-sample
  optimism, discussed [below](#training-is-in-sample).

## Complementarity

**Outcome matrix** (document level: all seven fields exact; controlled templates +
photos):

| | Donut doc correct | Donut doc wrong |
|---|---:|---:|
| **validation**, OCR doc correct | 109 (26.9%) | 90 (22.2%) |
| **validation**, OCR doc wrong | 100 (24.7%) | 106 (26.2%) |
| **train**, OCR doc correct | 1,486 (78.6%) | 42 (2.2%) |
| **train**, OCR doc wrong | 320 (16.9%) | 42 (2.2%) |

![Document-level success matrices for train and validation](../figures/phase5/success_matrix.png)

On validation, nearly half the observations (190/405) have exactly one pipeline
fully correct. At **field level** on validation templates: both correct 2,267, OCR
only 212, Donut only 153, both wrong 98 (of 2,730). By correct-field count:
OCR better on **109**, tie on **172**, Donut better on **109** of 390.

**Where each wins** (validation, identities of 15 where one pipeline was strictly
better):

![Heatmaps of OCR-better and Donut-better counts by family and severity](../figures/phase5/complementarity_by_severity.png)

Even on the **clean** template, OCR is better on 4 identities and Donut on 4.
Degradation shifts that balance only at the extremes. OCR wins on 12/15 at
overexposure 5 and 10/15 at downsampling 5. Donut wins on 8/15 at JPEG 3 and
overexposure 3.

### Most of the opportunity is content, not image quality

On validation templates, the oracle gains **137** fields over Always OCR and loses 1.
For each gained field we checked whether the *same identity and field* was already
"Donut only" on the clean card:

- **83 of 137** gained fields are such persistent cases (78 of them at severity > 0).
  Examples: OCR reads `alb_id/00`'s surname as `againi` instead of `agani` on all 26
  template observations, and Donut is right on 23 of them; `alb_id/01`'s surname is
  Donut-only 23 times;
  `alb_id/32`'s document number 22 times.
- Four identities (`alb_id/00`, `/56`, `/01`, `/32`) contribute **106 of the 136**
  net gained fields. Conversely, OCR is persistently right where Donut is wrong on
  `alb_id/12` given names (19 observations) and `alb_id/50` given names (10).

A router that sees only sharpness, brightness, contrast, and tail fractions cannot
tell `agani` from `againi`. The **degradation-driven** share, roughly the other 54
gained fields concentrated at extreme severities, is what Phase 6's v1 features
can plausibly reach. Expect any feature router to recover only a fraction of the
+4.98-point oracle gain. The training split has the same structure (163 of 341 gained
fields persistent from the clean card).

## Training is in-sample

Both extractors were fine-tuned on the clean template and photo of each training
identity. Their training rows are therefore partly memorized:

| | Train OCR | Train Donut | Validation OCR | Validation Donut |
|---|---:|---:|---:|---:|
| Clean template | 483/490 | **490/490** | 98/105 | 99/105 |
| Synthetic | 96.91% | 98.24% | 90.70% | 88.42% |
| Photo | 97.14% | 99.59% | 91.43% | 89.52% |
| Routing label (controlled) | OCR 1,505 / Donut 315 | | OCR 281 / Donut 109 | |
| Stronger fixed pipeline | **Donut** | | **OCR** | |

Donut memorizes more (it reaches 100% on clean training cards), so the **split
changes which pipeline looks stronger**. A Phase 6 router fitted on training labels
will learn from a world where Donut is almost never worse. Its decisions must be
selected and judged on validation rows, and the class balance difference must be
expected. Oracle gain on training controlled templates is +1.35 points (0.93–1.83)
against +4.98 on validation. Training rows understate how much disagreement unseen
identities produce.

## What the router can see

![Median quality features by family and severity on validation templates; grey band is the validation photo interquartile range](../figures/phase5/quality_features.png)

Validation template medians (clean → level 5):

- **Sharpness** collapses under blur (2,936 → 3) and downsampling (→ 24), but JPEG
  only lowers it about 3× (→ 1,006 at level 4) and *rises* again at level 5 (1,110).
  Underexposure lowers it **quadratically** (factor 0.15 → 68 ≈ 0.15² × 2,936),
  because the Laplacian scales with intensity. Sharpness is therefore not a pure blur
  measure.
- **Mean brightness and contrast** respond only to exposure. Blur, downsampling,
  and JPEG leave the mean unchanged at about 185.6.
- **Bright fraction** rises from 0.045 to 0.274 at overexposure level 1 and 0.927 at
  5. It *falls* under blur/downsampling, which soften the light card areas. **Dark
  fraction** stays near the ink baseline (0.036) until underexposure 5 (0.935).
- **Real photos sit in a different region.** Median photo sharpness is 193
  (validation) to 250 (train), comparable to blur level 2 on templates, with lower
  mean brightness (146–162). Rules learned on synthetic templates may not transfer to
  photos. With only 70 + 15 photos, this is a real limitation for Phase 6.

These features describe damage well for blur, downsampling, and exposure, and poorly
for JPEG. Whether they predict the *routing label* is Phase 6's question.

## Real capture conditions (descriptive)

Validation photos cover only six of eight conditions, with 1–5 photos each, so no
per-condition claim is meaningful. Across all 85 development photos, Donut was better
on 16 (12 train, 4 validation) and OCR on 9 (2 train, 7 validation). On training
highlight/reflection photos Donut was better on 6 of 7. Condition is confounded with
identity ([contract 10.7](../../EXPERIMENT_DESIGN.md#107-real-capture-evaluation)).
Table: [`capture_conditions.csv`](../../results/analysis/capture_conditions.csv).

## Latency

![Latency by pipeline and input group, and Donut latency versus generated tokens](../figures/phase5/latency.png)

One warm, GPU-synchronized request per observation and pipeline, batch 1, float32;
end-to-end includes preprocessing, crops, generation, decoding, parsing,
normalization, and validation, and excludes loading, rendering, scoring, and writes.

| Train + validation | OCR | Donut | Features |
|---|---:|---:|---:|
| Median end-to-end | 291 ms | 494 ms | 3.4 ms (CPU) |
| Mean, validation controlled | 294 ms | 496 ms | — |
| p95, validation controlled | 311 ms | 520 ms | 3.9 ms (all rows) |

- **OCR was faster on 2,295 of 2,295 paired observations**, so the tie-to-OCR rule is
  also the cheaper-route rule.
- Donut's cost tracks its output length. Normal outputs are 37–45 tokens. Structural
  failures that stop early are cheaper (down to 372 ms at 10 tokens). No input caused
  runaway generation to the 192-token limit.
- Computing all five features costs about **1.2% of an OCR request**.
- Oracle mean latency (351 ms on validation templates) assumes a free, perfect
  decision. A deployable router adds its feature cost, and a cascade would add a
  second model call.
- Drift check: median latency in the first vs second half of each pass was
  289.5/293.1 ms (OCR) and 495.0/492.4 ms (Donut).
- Peak CUDA allocation: OCR 256 MiB, Donut 1,145 MiB. Phase 4 measured 302/512 ms means
  under its six-block protocol, so this run's single-request protocol gives slightly
  lower means. Concurrency and tail latency under load are Phase 7.

Hardware: Intel i5-12400 (12 logical CPUs), 31 GiB RAM, NVIDIA GTX 1650 4 GiB,
Linux 7.3.3 (Fedora 44); Python 3.14.10, torch 2.14.1+cu130, transformers 5.19.0,
OpenCV 5.0.0, NumPy 2.5.3, pandas 3.0.5; 4 torch threads, 1 OpenCV thread. The OCR
pass took 13 minutes and the Donut pass 23 minutes.

## A consequence for the v1 routing objective

The contract's target is to stay within one point of the **stronger fixed pipeline**
while minimizing Donut usage ([13.5](../../EXPERIMENT_DESIGN.md#135-primary-routing-objective)).
It was written without assuming which pipeline is stronger. On validation the
stronger pipeline is OCR, which is also cheaper. If the test split agrees, **Always
OCR satisfies the target trivially with 0% Donut**, and the interesting question
becomes how much accuracy a router can add *above* Always OCR per percentage point of
Donut usage. The full tradeoff table reports that anyway, so no rule needs to change
now. But Phase 6 should decide, **before** test is unsealed, how it will present this
case. Changing the objective is a contract change ([section 18](../../EXPERIMENT_DESIGN.md#18-reproducibility-and-change-control))
and must not be made after seeing test results.

## Saved artifacts and reproduction

Tracked: [`results/benchmark.csv`](../../results/benchmark.csv),
[`pipeline_records.csv`](../../results/pipeline_records.csv),
[`field_scores.csv`](../../results/field_scores.csv), the
[`analysis/`](../../results/analysis/) tables, and [figures](../figures/phase5/).
Local and ignored, in `outputs/phase5_benchmark/20261127T113305588897Z/`: `policy.json`,
`environment.json`, `source_hashes.json` and copies of 18 sources/configs,
`observations.jsonl` (SHA-256 `3a84500d…`), `development_records.jsonl` (`8aba2a68…`),
`blocks.json` (memory), `completion.json`, and `sealed_test/`.

```bash
PYTHONPATH=src .venv/bin/python -m experiments.run_benchmark     # new named run, ~36 min GPU
PYTHONPATH=src .venv/bin/python -m experiments.build_benchmark   # deterministic tables + figures
PYTHONPATH=src .venv/bin/python -m experiments.verify_phase5     # audit without GPU
```

A rerun creates a new run ID and new latencies. It is a separate experiment and must
not replace this report's tables silently.

## Limitations

- **15 validation identities.** Every validation number rests on them. Intervals are
  wide, per-severity points move by up to 7 fields with one identity, and validation
  photos miss two capture conditions.
- **Training rows are in-sample** for both models and flip which pipeline looks
  stronger.
- **One layout, synthetic mock data, ground-truth corners, known OCR geometry**, and
  four isolated degradation families ([contract 19](../../EXPERIMENT_DESIGN.md#19-interpretation-boundaries)).
- **One latency measurement per request** on one consumer GPU, sequential, with no
  concurrency. Not tail-latency evidence.
- OCR confidence was not recorded: the frozen pipeline does not expose it, and the
  contract defers confidence-aware routing. The shared validators' accept/reject
  flags are recorded (`*_semantically_valid`), but they are not correctness. On
  validation controlled templates, **220 of OCR's 251** and **187 of Donut's 310**
  wrong fields still passed the validators.
- The non-monotone points and OCR's recovery at overexposure 5 were not investigated.

## Decision

Adopt run `20261127T113305588897Z` as the Phase 5 benchmark. Routing research is
**worth continuing**: the oracle shows +4.98 points of headroom (2.09–8.17) at
27.9% Donut usage on unseen identities. Phase 6 must:

- fit on training rows, select on validation rows, and keep test sealed until every
  routing policy is frozen;
- expect the quality-feature router to address mainly the degradation-driven share
  of the gain, and report how much of the oracle gap remains;
- settle how to report the objective if OCR is both stronger and cheaper, before
  unsealing test.
