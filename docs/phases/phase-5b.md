# Phase 5b — A stronger expensive path (contract v2)

**Complete: 2026-12-03.** Phase 5 showed that Donut, the planned expensive path,
was not more accurate than OCR on unseen cards, so a router had little to
trade. [Contract v2](../../EXPERIMENT_DESIGN.md#22-contract-version-2-2026-12-02)
added a third pipeline. A zero-shot vision-language model was selected by a
frozen rule, frozen as `vlm_v1`, and run on the same 2,700 observations, with
the test outputs sealed until Phase 6 froze its routers.

## Result in one paragraph

`vlm_v1` (Qwen3-VL-4B-Instruct, prompt `p2_en_compact`, greedy, no
fine-tuning) reads **99.68%** of validation fields (2,826/2,835) against
OCR's **90.83%** and Donut's **88.68%**, with no unparseable reply in 2,700. It
barely degrades with severity (blur 5: 102/105 fields versus OCR's 79). It costs
about 4 s per card on an L4, roughly 14× OCR's latency. On validation the
OCR/VLM oracle gains only **0.07 points** over Always VLM, so the router's job
becomes saving VLM calls rather than gaining accuracy. On the sealed test split,
opened once after Phase 6, the VLM still beats OCR (**97.50% vs 95.59%**).
Its errors are name hallucinations that repeat on every view of a few
identities. Reports: [selection](../experiments/vlm-selection.md),
[benchmark](../experiments/vlm-benchmark.md).

## Deliverables against the roadmap

| [Roadmap](../../PROJECT.md#phase-5b--add-a-stronger-expensive-path-contract-v2) task | Delivered | Evidence |
|---|---|---|
| 1. Openly licensed candidates that fit a 24 GB GPU | Qwen3-VL-8B, Qwen3-VL-4B (Apache-2.0), GLM-OCR (MIT), revisions pinned | [`vlm_selection_v1.json`](../../configs/vlm_selection_v1.json) |
| 2. Prompt development on training cards only, every revision recorded | two prompt runs on 140 training observations; revision `p2_en_compact` and its reason stored in the config | [selection report, stage 1](../experiments/vlm-selection.md#stage-1--prompt-development-on-training-cards) |
| 3. Selection on validation by a frozen rule; fine-tune only if needed | 4B chosen (within 0.5 points of 8B, faster); beats OCR by 8.90 points, so no fine-tuning | [selection report, decision](../experiments/vlm-selection.md#decision) |
| 4. Freeze `vlm_v1` | revision, prompt, decoding, and SHA-256 of all 13 weight files | [`vlm_pipeline_v1.json`](../../configs/vlm_pipeline_v1.json), [`freeze_vlm.py`](../../experiments/freeze_vlm.py) |
| 5. Run on all 2,700 observations, pixel-hash checked, test sealed | run `20261203T005650756215Z`, 8 L4 containers, 0 hash mismatches, test SHA-256 committed | [`run_vlm_benchmark.py`](../../experiments/run_vlm_benchmark.py), [commitment](../../results/vlm_sealed_test_commitment.json) |
| 6. Three-pipeline and OCR/VLM tables | `benchmark_v2.csv` (2,295 rows), field scores, five analysis tables, three figures | [`build_benchmark_v2.py`](../../experiments/build_benchmark_v2.py), [`results/analysis_v2/`](../../results/analysis_v2/), [`docs/figures/phase5b/`](../figures/phase5b/) |
| Done when: reports, learning notes, guide complete | two reports, one learning note, Modal guide | below |

## Decisions made in this phase

- **Zero-shot first.** The frozen rule allowed fine-tuning only if no candidate
  beat Always OCR. The 4B model beat it by almost 9 points, so the project did
  not pay for, or risk overfitting with, VLM fine-tuning.
- **4B over 8B.** 0.18 points less accurate, faster, and half the GPU memory
  (8.8 vs 17.0 GiB). The rule's 0.5-point tie band decided it.
- **Run the GPU work on Modal**, not the local GTX 1650 (4 GB). The image,
  volumes and exported bases are described in the
  [Modal guide](../guides/modal-usage.md). Inputs are re-rendered remotely
  and must match the Phase 5 pixel hashes, so the VLM saw exactly the same
  pixels as OCR and Donut.
- **Seal the VLM's test outputs like Phase 5's.** Both test files were opened
  together, once, after the routing policies were frozen
  ([unseal record](../../results/test/unseal_record.json)).

## Reusable source added

| Module | Public boundary | Tests |
|---|---|---|
| [`vlm.py`](../../src/kyc_router/vlm.py) | `load_vlm_pipeline(manifest)` → `VlmPipeline` with `extract(rgb)`; `parse_json_fields` (strict JSON, one optional fence, no repair); `build_prompt` | [`test_vlm.py`](../../tests/test_vlm.py) (7 tests, model-free) |

Remote execution helpers live in [`experiments/modal_runtime.py`](../../experiments/modal_runtime.py)
(image and volumes) because they are infrastructure, not package behavior.

## Learning material

| Document | Concepts |
|---|---|
| [Vision-language models](../learning/vision-language-models.md) | what a VLM is (vision encoder, projector, language model), image tokens, chat templates, zero-shot extraction with a JSON prompt, greedy decoding, strict parsing, contamination, hallucination |
| [Modal usage guide](../guides/modal-usage.md) | serverless GPUs, images, volumes, secrets, cost control |
| [Notebook 07](../../notebooks/07_vlm_and_routing.ipynb) | executed workshop for Phases 5b and 6 |

## Limitations

- **Contamination is possible.** MIDV-2020 is public; card text could be
  memorized, although the test failures argue against simple memorization.
- **Different hardware.** OCR and Donut were timed on a GTX 1650, the VLM on an
  L4. Matched-hardware serving latency is measured in Phase 7.
- **Identity-shaped errors.** On test, one identity's surname is wrong on 26
  of 27 views; 25 of them contain Cyrillic letters inside a Latin name. A deployment
  would need a script and character-set validator that the current semantic
  checks do not have.
- **Validation and test disagree** by 2.2 points for the VLM and 4.8 for OCR;
  15 identities per split is small.

## Cost

Selection about $0.85 and the benchmark about $2.87 of Modal GPU time at list
price (covered by the monthly credit).

## Handoff to Phase 6

Phase 6 fits routers for both pairs (v1 OCR/Donut, v2 OCR/VLM) on
`results/benchmark_v2.csv` train rows, selects on validation, freezes them, and
only then unseals both test files.
