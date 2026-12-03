# VLM selection: which vision-language model becomes `vlm_v1`?

**Runs (2026-12-02/03):**

| Stage | Split | Run | Candidates |
|---|---|---|---|
| Prompt development | train (140 obs) | `outputs/vlm_selection/20261202T234547123909Z` | Qwen3-VL-8B / p1_en, Qwen3-VL-4B / p1_en, GLM-OCR / glm_official |
| Prompt development | train (140 obs) | `outputs/vlm_selection/20261203T000419134989Z` | Qwen3-VL-8B / p2_en_compact, Qwen3-VL-4B / p2_en_compact |
| Selection | validation (405 obs) | `outputs/vlm_selection/20261203T002050808903Z` | all three, prompts fixed by prompt development |

**Script:** [`experiments/vlm_selection.py`](../../experiments/vlm_selection.py).
**Rules (frozen before any validation scoring):** [`configs/vlm_selection_v1.json`](../../configs/vlm_selection_v1.json),
[contract 22.3](../../EXPERIMENT_DESIGN.md#223-third-pipeline-an-instruction-following-vision-language-model).
**Concepts:** [vision-language models](../learning/vision-language-models.md).

## Question

Contract v2 needs an *expensive* path that is actually better than OCR, which
Donut was not. Can an off-the-shelf, openly licensed VLM, used zero-shot with a
fixed prompt, beat Always OCR's **90.81%** validation Macro Field EM on the
390 controlled template observations? If several can, which one should the
router call?

## Setup

| Item | Value |
|---|---|
| Candidates | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd0`, `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281ec` (Apache-2.0), `zai-org/GLM-OCR` @ `2e85a628` (MIT) |
| Hardware | Modal, NVIDIA L4 (24 GB), one request at a time per container, bf16 |
| Software | Python 3.13, torch 2.14.1+cu130, transformers 5.19.0 (image in [`modal_runtime.py`](../../experiments/modal_runtime.py)) |
| Decoding | greedy (`do_sample=false`, `num_beams=1`), `max_new_tokens=256` |
| Parsing | one JSON object, at most one Markdown fence, no repair ([`vlm.py`](../../src/kyc_router/vlm.py)); anything else is a structural failure |
| Inputs | re-rendered remotely from the exported canonical bases; every image matched its Phase 5 pixel hash |
| Scoring | the Phase 5 scorer: normalized exact match per field, CER, Document EM |
| Timing | inside the container, GPU-synchronized; end-to-end = preprocessing + generation + parsing |

The test split was not rendered, run, or scored.

## Stage 1 — prompt development on training cards

Each candidate read the clean template and the rectified photo of all 70
training identities (140 observations, 980 field samples).

| Candidate / prompt | Correct fields (all) | Clean templates | Photos | CER | Document EM | Structural failures | Median ms | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B / p1_en | 966/980 | 490/490 | 476/490 | 0.61% | 94.3% | 0 | 6,692 | 17,042 |
| Qwen3-VL-4B / p1_en | 965/980 | 488/490 | 477/490 | 0.53% | 91.4% | 0 | 3,977 | 8,784 |
| GLM-OCR / glm_official | 822/980 | 415/490 | 407/490 | 18.0% | 1.4% | 0 | 1,755 | 2,330 |
| Qwen3-VL-8B / p2_en_compact | 965/980 | 490/490 | 475/490 | 0.63% | 94.3% | 0 | 6,036 | 17,044 |
| Qwen3-VL-4B / p2_en_compact | 968/980 | 489/490 | 479/490 | 0.49% | 93.6% | 0 | 5,254 | 8,791 |

Observations from reading the outputs:

- **Both Qwen models already read clean training cards almost perfectly.**
  Every one of the 8B model's 15 errors with `p2_en_compact` is on a
  photograph. Eleven are on samples 60–69, the capture condition with strong
  highlights and reflections. There the model drops or invents characters
  (`Bardh`, `12-1999`) or loses a diacritic (`Aferdita`). Errors are spread
  over all fields rather than one systematic field problem.
- **GLM-OCR's weakness is the prompt, not reading.** Its official prompt is only
  the JSON skeleton. It answers `"nationality": "Albanian"` where the card
  prints `Shqiptare/Albanian`, so nationality is right on 1.4% of cards, and its
  document numbers occasionally gain characters. The frozen rule gave GLM-OCR its
  official prompt, so it was not re-prompted; it entered selection as frozen.
- **p1_en replies were pretty-printed JSON.** The revision `p2_en_compact` asks
  for a single line to cut generated tokens. It kept the same accuracy, but the
  8B reply fell only from 94 to 85.5 median tokens: field values, not
  whitespace, dominate the reply. Qwen tokenizes digits one by one, so a
  9-digit number and two dates alone cost about 30 tokens.
- **Latency varies between containers.** The 4B model's median was 3,977 ms in
  one run and 5,254 ms in the next with almost the same token count. Different
  L4 hosts are not interchangeable timing environments, so speed comparisons
  between candidates are only reliable within one run.

**Decision (before validation):** both Qwen candidates enter selection with
`p2_en_compact`; GLM-OCR keeps `glm_official`. The reasoning is stored with
the configuration (`prompt_development_decision`).

## Stage 2 — selection on validation

All 405 validation observations (15 identities × clean template, 25
degradations, rectified photo). The selection metric is Macro Field EM on the
390 controlled template observations (2,730 field samples), the same metric
and rows as Phase 5's Always OCR **90.81%**.

| Candidate / prompt | Controlled templates (metric) | Clean | Photos | CER (all) | Document EM (all) | Structural failures | Median ms | Peak GPU MiB | Load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B / p2_en_compact | **99.89%** (2,727/2,730) | 105/105 | 105/105 | 0.01% | 99.3% | 0 | 6,150 | 17,044 | 18.9 |
| Qwen3-VL-4B / p2_en_compact | **99.71%** (2,722/2,730) | 105/105 | 104/105 | 0.08% | 98.0% | 0 | 5,132 | 8,791 | 7.2 |
| GLM-OCR / glm_official | 85.20% (2,326/2,730) | 89/105 | 90/105 | 16.4% | 4.4% | 0 | 1,820 | 2,330 | 3.3 |
| *Phase 5 Always OCR (reference)* | *90.81%* | | | | | | | | |
| *Phase 5 Always Donut (reference)* | *88.64%* | | | | | | | | |

Per-field Exact Match over all 405 observations:

| Field | 8B | 4B | GLM-OCR |
|---|---:|---:|---:|
| document_number | 99.26% | 100% | 95.06% |
| surname | 100% | 99.75% | 99.75% |
| given_names | 100% | 98.02% | 99.01% |
| date_of_birth | 100% | 100% | 100% |
| expiry_date | 100% | 100% | 96.79% |
| nationality | 100% | 100% | 5.93% |
| sex | 100% | 100% | 100% |

Where the Qwen models still fail:

- **8B (3 field errors):** one identity's 9-digit document number `098923228`,
  read correctly on the clean view but as `0989232228` on three mildly degraded
  views (downsampling 2 and 3, blur 2). The model inserted one extra digit, the
  same way each time.
- **4B (9 field errors):** eight given names and one surname, all under strong
  blur, downsampling, or JPEG (severity 3–5) plus one photo. Most are
  plausible Albanian names one or two letters away (`Deruntina`, `Denjeta`,
  `Albán`) or diacritic confusions (`Arbërië`, `Arbérie`). On one blurred card
  it swapped surname and given name.

## Decision

The frozen rule is: pick the most accurate candidate. If two are within 0.5
points, pick the faster. Fine-tune only if the chosen candidate does not beat
90.81%.

1. Most accurate: Qwen3-VL-8B, 99.89%.
2. Qwen3-VL-4B is 0.18 points lower, within 0.5, and faster in this run
   (5,132 vs 6,150 ms median, measured in the same run).
3. **`vlm_v1` = Qwen3-VL-4B-Instruct with `p2_en_compact`**, frozen in
   [`configs/vlm_pipeline_v1.json`](../../configs/vlm_pipeline_v1.json) with
   the revision and SHA-256 of all 13 snapshot files.
4. It beats Always OCR by 8.90 points on the selection metric, so **no
   fine-tuning** was done.

The 4B model also needs half the GPU memory (8.8 vs 17.0 GiB), which matters
for the serving phase. It could share a 24 GB GPU or run on a smaller one.

## Interpretation and caveats

- **The expensive path is now genuinely better.** Phase 5 asked a router to
  choose between two paths of similar accuracy. Contract v2's pair has a large
  accuracy gap (≈9 points on validation templates), which is the situation in
  which routing can trade cost for accuracy.
- **Contamination cannot be ruled out.** MIDV-2020 is public. A pretrained VLM
  may have seen these synthetic identities or their template. The
  *degradations* are rendered by this project and are new, but card text could
  still be memorized. The result describes this benchmark, not unseen real ID
  cards ([learning note](../learning/vision-language-models.md)).
- **The speed difference is smaller than the size difference.** Halving the
  parameters saved only about 17% latency. Generation here is batch size one
  with Hugging Face `generate`, so per-token overhead and the ~860-token image
  prompt dominate. Faster serving stacks (continuous batching, compiled
  kernels) were out of scope and were not tried.
- **Validation is small.** 15 identities. The test evaluation in
  [Phase 6](routing.md) is the unbiased check of `vlm_v1`.
- **No structural failures.** Every reply in all three stages parsed as one
  JSON object with the seven keys.

## Cost

About 30 L4-minutes for prompt development and 32 L4-minutes for selection, about $0.85 at
Modal's list price, plus model downloads on CPU.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection::download   # once
PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection --stage prompt_development
PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection --stage prompt_development \
    --candidates qwen3_vl_8b,qwen3_vl_4b --prompt p2_en_compact
PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection --stage selection
PYTHONPATH=src:. .venv/bin/modal run -m experiments.freeze_vlm --candidate qwen3_vl_4b \
    --prompt p2_en_compact --selection-run outputs/vlm_selection/20261203T002050808903Z
```

Setup of the Modal account, volumes, and bases: [Modal usage guide](../guides/modal-usage.md).
Next: the frozen model on all 2,700 observations, in the [VLM benchmark](vlm-benchmark.md).
