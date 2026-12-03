# VLM benchmark: `vlm_v1` on all 2,700 observations

**Run:** `outputs/vlm_benchmark/20261203T005650756215Z` (2026-12-03).
**Scripts:** [`run_vlm_benchmark.py`](../../experiments/run_vlm_benchmark.py) (inference),
[`build_benchmark_v2.py`](../../experiments/build_benchmark_v2.py) (scoring and tables).
**Model:** [`configs/vlm_pipeline_v1.json`](../../configs/vlm_pipeline_v1.json), chosen in the
[VLM selection](vlm-selection.md).
**Contract:** [22.7](../../EXPERIMENT_DESIGN.md#227-procedure-and-the-sealed-test-split).
**Executed analysis:** [notebook 07](../../notebooks/07_vlm_and_routing.ipynb).

## Question

Phase 5 measured OCR and Donut on 2,700 observations: 100 identities × (clean
template, 5 degradation families × 5 severities, rectified photo). With the
frozen VLM on the same observations, three questions follow:

1. Where does the VLM hold up where OCR breaks?
2. How much room is there for an OCR/VLM router: how often does each win, and
   what would a perfect router gain?
3. What does the VLM cost per card?

## Setup

| Item | Value |
|---|---|
| Pipeline | `vlm_v1` = Qwen3-VL-4B-Instruct @ `ebb281ec`, prompt `p2_en_compact`, greedy, `max_new_tokens=256` ([manifest](../../configs/vlm_pipeline_v1.json), SHA-256 `a833b0a9…`) |
| Observations | the same 2,700 as Phase 5: train 1,890, validation 405, test 405 |
| Inputs | re-rendered remotely from the exported canonical bases; every image matched its Phase 5 pixel hash |
| Hardware | Modal, 8 × NVIDIA L4, one request at a time per container, 3 warm-up requests per container, seed 2026 |
| Scoring | the Phase 5 scorer (normalized exact match per field, CER, Document EM), applied by `build_benchmark_v2.py` |
| Timing | inside the container, GPU-synchronized; end-to-end = preprocessing + generation + parsing |
| Wall time | 1,616 s for all 2,700 observations on 8 containers |

**Sealing.** The 405 test records were written to `sealed_test/records.jsonl`,
hashed (`e4ed10ab…`, [commitment](../../results/vlm_sealed_test_commitment.json)),
and not opened until every routing policy was frozen in
[`router_policies_v1.json`](../../configs/router_policies_v1.json). They were
unsealed once, at 2026-12-03T01:29:08Z
([record](../../results/test/unseal_record.json)). The test section below
comes from that unseal; everything above it was written from train and
validation only.

**Hardware caveat.** The OCR and Donut latencies come from Phase 5 on the
local GTX 1650. The VLM ran on an L4. Latency columns compare *deployments as
measured*, not the models on equal hardware. Served latency on matched cloud
GPUs is measured in [distributed serving](distributed-serving.md).

## Results on the development splits

Macro Field EM over all observations of each split, with field-level counts and
the 95% bootstrap interval clustered by identity (as in Phase 5).

| Split | Pipeline | Correct fields | Macro Field EM [95% CI] | Document EM | CER | Semantically invalid | Median ms | p95 ms |
|---|---|---:|---|---:|---:|---:|---:|---:|
| train | OCR (GTX 1650) | 12,831/13,230 | 96.98% [95.91, 97.94] | 80.85% | 0.78% | 38 | 291 | 311 |
| train | Donut (GTX 1650) | 13,012/13,230 | 98.35% [97.84, 98.83] | 95.56% | 1.33% | 37 | 494 | 519 |
| train | **VLM (L4)** | **13,144/13,230** | **99.35%** [98.93, 99.67] | 96.08% | 0.19% | 3 | 3,994 | 5,245 |
| validation | OCR | 2,575/2,835 | 90.83% [87.09, 94.50] | 49.14% | 1.87% | 33 | 292 | 311 |
| validation | Donut | 2,514/2,835 | 88.68% [85.04, 92.24] | 51.60% | 4.60% | 47 | 495 | 520 |
| validation | **VLM** | **2,826/2,835** | **99.68%** [99.44, 99.89] | 98.02% | 0.08% | 0 | 3,984 | 5,221 |

No reply failed to parse (0 structural failures of 2,700). The VLM is
pretrained, not trained on our train split, so its train and validation numbers
are both held-out readings. OCR and Donut were fine-tuned on train, so their
train numbers are in-sample.

![Accuracy versus severity for three pipelines](../figures/phase5b/accuracy_vs_severity_v2.png)

### 1. Where the VLM holds up where OCR breaks

Correct fields at **severity 5** (strongest degradation), validation, 105 field
samples per family:

| Family | OCR | Donut | VLM |
|---|---:|---:|---:|
| blur | 79 | 71 | **102** |
| downsampling | 97 | 80 | **103** |
| JPEG | 95 | 97 | **104** |
| underexposure | 97 | 97 | **105** |
| overexposure | 96 | 52 | **105** |

On training identities the same pattern holds: at blur 5 OCR reads 406/490
fields and the VLM 483/490 ([severity table](../../results/analysis_v2/severity_curves.csv)).
The VLM's curve is almost flat. OCR's errors concentrate where text strokes
merge (blur, downsampling); Donut's collapse under overexposure is the Phase 5
finding, unchanged.

The VLM is not uniformly better. On the 70 **rectified training photos** it
read 479/490 fields, Donut 488 and OCR 476. Photos with strong highlights
(samples 60–69) remain hard for every reader.

### 2. Room for an OCR/VLM router

Per-observation outcomes, Document EM ([outcome matrix](../../results/analysis_v2/outcome_matrix_ocr_vlm.csv)):

| Split | Both right | OCR only | VLM only | Both wrong |
|---|---:|---:|---:|---:|
| train | 1,481 | 47 | 335 | 27 |
| validation | 197 | 2 | 200 | 6 |

![Who succeeds where](../figures/phase5b/success_matrix_ocr_vlm.png)

The oracle (per observation, the pipeline with more correct fields; ties go to
OCR) on validation reaches 2,828/2,835 = **99.75%** with the VLM on 49.6% of
observations. Always VLM is already 99.68%. **The oracle's gain over the
stronger fixed pipeline is 0.07 points on validation** (0.41 on train). Nearly
all of the routing headroom is cost, not accuracy: on half of the cards OCR is
already right, and a router that sends those to OCR saves about 3.7 s each.

This changes what Phase 6 can hope for. In the Phase 5 OCR/Donut pair the
oracle beat the stronger pipeline by 5.0 points, but no feature could find the
cards. In the OCR/VLM pair there is almost no accuracy to gain, and the router's
job is to **keep VLM accuracy while calling it less**.

### 3. Cost per card

![Latency of the three pipelines](../figures/phase5b/latency_three_pipelines.png)

Median VLM end-to-end time is 3,984 ms on validation; median reply length is
95 tokens. At Modal's L4 list price ($0.000222/s,
[prices](../../configs/serving_prices_v1.json)) that is about **$0.00088 per
card** of GPU time, or $0.88 per 1,000 cards, before idle time, cold starts
and the region multiplier. OCR is about 14× faster on a smaller GPU. The served
cost of each policy, including idle capacity, is measured in
[distributed serving](distributed-serving.md).

## Test split (after unseal)

Field-level counts over 405 test observations (15 identities, 2,835 field
samples):

| Pipeline | Correct fields | Macro Field EM [95% CI] | Document EM | CER |
|---|---:|---|---:|---:|
| OCR | 2,710 | 95.59% [94.22, 97.00] | 72.59% | 1.05% |
| Donut | 2,460 | 86.77% [81.44, 91.57] | 43.95% | 5.26% |
| **VLM** | **2,764** | **97.50%** [95.45, 99.26] | 83.21% | 0.56% |

**The VLM beats OCR on the sealed test split**, by 1.91 points, and at every
severity level from 2 upward. But both moved relative to validation: OCR rose
from 90.8% to 95.6% and the VLM fell from 99.7% to 97.5%. Fifteen identities
per split means a few people dominate each number.

Where the VLM fails on test (68 imperfect observations, 0 structural failures):

| Identity | VLM wrong views | Field | What the VLM wrote |
|---|---:|---|---|
| alb_id/71 | 26 of 27 | surname | 25 × `Gacafери`, which looks right but ends in three Cyrillic letters (е, р, и); 1 × `Gacafari` |
| alb_id/76 | 14 | given name | `Diełlza`, `Dieliza`, `Die llza` (a Polish `ł`, split or substituted letters) |
| alb_id/65 | 13 | given name | `Bler ta`, `Bierta`, `Blera` |
| alb_id/53 | 7 | given name | `Azëm` / `Azem` diacritic confusion |

These are **script and diacritic hallucinations**: the language model's prior
over plausible names overrides the pixels. Identity 71 alone costs 26 fields
and is wrong on 26 of its 27 views, including the clean template, so it is not
caused by degradation. Those 25 Cyrillic outputs are the only non-Latin
characters the VLM produced in all 2,700 replies. A one-line "Latin script
only" check on the surname would have flagged every one of them; the frozen
semantic validators do not check script, so neither the scorer's validity flag
nor the router could see them. OCR's test errors are spread more evenly (111
imperfect observations, worst identity 17). Document-level outcomes:

| Both right | OCR only | VLM only | Both wrong |
|---:|---:|---:|---:|
| 243 | 51 | 94 | 17 |

On test, OCR is the only correct reader on 51 cards versus 2 on validation, so
an OCR-first policy has much more room on test than validation suggested.
[Routing](routing.md) shows what that did to the frozen policies.

## Interpretation and limitations

- **Goal met: the expensive path beats OCR.** On every split, and on the
  sealed test split with policies frozen in advance.
- **Errors are identity-shaped, not degradation-shaped.** The VLM's failures
  repeat on every view of a few identities. Splitting by identity was the right
  design; a random split by observation would have hidden this.
- **Contamination is still possible** (see [VLM selection](vlm-selection.md)).
  The test failures are evidence against simple memorization of these names,
  but not proof of its absence.
- **Hardware differs** between the Phase 5 rows (GTX 1650) and the VLM rows
  (L4). Latency ratios are deployment facts, not model facts.
- **Small splits.** 15 validation and 15 test identities. The validation-to-test
  swing (−2.2 points for the VLM, +4.8 for OCR) is larger than either split's
  sampling noise suggests in isolation; treat per-split numbers as ±3 points.

## Cost

8 L4 containers for 1,616 s ≈ 3.6 L4-hours ≈ **$2.87** at list price.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/modal run -m experiments.run_vlm_benchmark
PYTHONPATH=src:. .venv/bin/python -m experiments.build_benchmark_v2 outputs/vlm_benchmark/20261203T005650756215Z
# after routing policies are frozen (unseals the test split once):
PYTHONPATH=src:. .venv/bin/python -m experiments.evaluate_test
```

## Decision

`vlm_v1` is the expensive pipeline of routing pair v2 (OCR/VLM). Because the
validation oracle gain over Always VLM is only 0.07 points, the Phase 6 target
for the v2 pair is to stay within 1 point of Always VLM while minimizing VLM
calls (contract 13.5), not to beat it.
