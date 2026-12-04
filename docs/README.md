# Documentation map

Start with the [project roadmap](../PROJECT.md) for scope and phase status, then
the [experimental contract](../EXPERIMENT_DESIGN.md) for the authoritative
evaluation rules. This directory separates delivered work, measured evidence,
learning material, and workshop plans so later phases can grow without mixing
those purposes.

## Delivered phases

- [Phase 2 — Image processing](phases/phase-2.md): canonical images, known field
  crops, frozen degradations, checks, and capture limitations.
- [Phase 3 — OCR pipeline](phases/phase-3.md): adopted pipeline, reusable source,
  verification, remaining errors, and the handoff to the next phase.
- [Phase 4 — OCR-free pipeline](phases/phase-4.md): selected Donut path, executed
  learning workshops, training/resource evidence, matched comparison, and verified source.
- [Phase 5 — Benchmark dataset](phases/phase-5.md): frozen quality features, both
  pipelines on 2,700 clean/degraded/photo observations, oracle and complementarity
  on train/validation, sealed test records.
- [Phase 5b — A stronger expensive path](phases/phase-5b.md) (contract v2): a
  zero-shot VLM selected by a frozen rule, frozen as `vlm_v1`, and benchmarked on
  the same 2,700 observations.
- [Phase 6 — Router](phases/phase-6.md): threshold, tree, and cascade policies for
  both pairs, fit on train, selected on validation, frozen, then tested once.
- [Phase 7 — Distributed serving](phases/phase-7.md): gateway, OCR, and VLM nodes
  on two providers; network, queues, load shedding, a hidden platform timeout,
  and balancing across unequal GPUs (failure and cold-start runs not executed).
- [Phase 8 — Final write-up](phases/phase-8.md): the main comparison, regimes,
  ablations, failure gallery, and the project's final statement.

Phase 0 decisions live in the experimental contract. Phase 1's investigation is
the executed [dataset notebook](../notebooks/01_explore_midv.ipynb); no duplicate
phase report is needed.

Phase 4's [delivery record](phases/phase-4.md) records the completed audit.
All [A](../notebooks/05a_donut_foundations.ipynb),
[B](../notebooks/05b_donut_dataset.ipynb),
[C](../notebooks/05c_donut_finetuning.ipynb), and
[D](../notebooks/05d_donut_evaluation.ipynb) workshops have executed, with trained
weights, actual comparison evidence, and reusable whole-image inference. The
[workshop plan](workshops/phase-4.md) maps the delivered learning sequence.

Phase 5's executed [benchmark workshop](../notebooks/06_benchmark_analysis.ipynb)
reads only the tracked benchmark tables, so it runs without models or data.

Contract v2 has two executed workshops that read only tracked tables:
[07](../notebooks/07_vlm_and_routing.ipynb) (VLM, routing labels, frozen routers,
the test evaluation) and [08](../notebooks/08_serving_and_final.ipynb) (one
request taken apart, probes, queues, served comparison, final statement).

## Use and maintain the code

- [Application architecture](architecture.md): the small package, its input
  boundary, file responsibilities, and intentionally deferred features.
- [OCR usage](guides/ocr-usage.md): environment setup, loading local weights,
  extracting fields, scoring, reproduction, and tests.
- [Donut usage](guides/donut-usage.md): exact trained artifact restoration,
  whole-image API, structural failures, scoring, CPU/GPU, and reproduction.
- [Benchmark usage](guides/benchmark-usage.md): the `results/` tables and their
  columns, which columns a router may use, rebuilding, and the sealed-test rules.
- [Modal usage](guides/modal-usage.md): account setup, the GPU image and volumes,
  remote experiments, deploying and stopping serving nodes, region pinning, prices,
  and pitfalls. The E2B CPU nodes are driven by
  [`serving_cluster.py`](../experiments/serving_cluster.py); its docstring lists
  every command.
- [Class demo](guides/class-demo.md): a two-minute, offline presentation page in
  `demo/` that replays recorded requests; the script, what is real versus drawn,
  rebuilding its data, and its limits.

## Experiment evidence

These reports describe named runs, not whichever model happens to be loaded now.

| Report | Question answered | Executable record |
|---|---|---|
| [Pretrained OCR baseline](experiments/ocr-baseline.md) | How accurate and fast was the original recognizer, and what failed? | [04c](../notebooks/04c_ocr_evaluation.ipynb) |
| [OCR fine-tuning](experiments/ocr-finetuning.md) | What changed after adaptation, including regressions and cost? | [04d](../notebooks/04d_ocr_finetuning.ipynb) |
| [OCR resource lab](experiments/ocr-resource-profile.md) | What do transfers, cache hits, CPU quotas, batching, and queues cost? | [04e](../notebooks/04e_ocr_resource_lab.ipynb) |
| [Donut foundations / feasibility](experiments/donut-feasibility.md) | What does the pretrained path do, which complete training steps fit, and which resource attempts fail? | [05a](../notebooks/05a_donut_foundations.ipynb), [05b](../notebooks/05b_donut_dataset.ipynb) |
| [Donut fine-tuning](experiments/donut-finetuning.md) | How did bounded adaptation learn the task, which checkpoint was selected, and what errors remain? | [05c](../notebooks/05c_donut_finetuning.ipynb) |
| [OCR/Donut comparison](experiments/ocr-donut-comparison.md) | How do fixed-path accuracy, failures, matched latency, memory, and source/reload parity compare? | [05d](../notebooks/05d_donut_evaluation.ipynb) |
| [Quality-feature calibration](experiments/quality-feature-calibration.md) | What do "very dark" and "nearly saturated" mean, frozen without outcomes or test pixels? | [script](../experiments/calibrate_quality_features.py) |
| [Degradation benchmark](experiments/degradation-benchmark.md) | Where does each pipeline win across clean, degraded, and real inputs, and how much could a perfect router gain? | [06](../notebooks/06_benchmark_analysis.ipynb) |
| [Modal feasibility](experiments/modal-feasibility.md) | Can a remote GPU reproduce the frozen pipelines exactly, and what does the network cost? | [script](../experiments/modal_feasibility.py) |
| [VLM selection](experiments/vlm-selection.md) | Which zero-shot VLM and prompt become `vlm_v1`, by a rule frozen in advance? | [script](../experiments/vlm_selection.py) |
| [VLM benchmark](experiments/vlm-benchmark.md) | Where does the VLM beat OCR, how much routing room remains, and what does it cost? Includes the test split after unseal | [07](../notebooks/07_vlm_and_routing.ipynb) |
| [Routing](experiments/routing.md) | Which policies were frozen for each pair, and how did they do on the one-time test? | [07](../notebooks/07_vlm_and_routing.ipynb) |
| [Distributed serving](experiments/distributed-serving.md) | What do network, placement, queues, shedding, and balancing do to the served router? (E6 failure and E7 cold start not run) | [08](../notebooks/08_serving_and_final.ipynb) |
| [Final evaluation](experiments/final-evaluation.md) | Where does routing pay, when does each reader break, what do ablations and failures show? (post-test analysis) | [08](../notebooks/08_serving_and_final.ipynb) |

The resource lab is a bounded curiosity experiment. Its faster variants are not
automatically adopted, and it does not replace the later model-comparison or
serving/load benchmark.

## Learn the methods

Read these alongside the notebooks rather than treating them as prerequisites
to finish before trying anything.

1. [OCR overview](learning/OCR.md): recognition strategies, processors, and TrOCR.
2. [Generation and timing](learning/ocr-generation-and-timing.md): patches,
   attention, autoregressive decoding, caching, and completed GPU timing.
3. [Evaluation](learning/ocr-evaluation.md): Exact Match, edit distance, CER,
   complete-record accuracy, and honest interpretation.
4. [Fine-tuning](learning/ocr-finetuning.md): labels, teacher forcing, loss,
   gradients, optimization, memory, and checkpoint selection.
5. [Resource profiling](learning/ocr-resource-profiling.md): transfer costs,
   memory accounting, cache validity, CPU budgets, and overload.
6. [OCR-free extraction](learning/ocr-free.md): whole-image generation,
   structured targets, training versus inference, and memory feasibility;
   executed foundations, whole-image hierarchy, decoding/structure, and comparison.
7. [Donut training](learning/donut-training.md): target grammar/vocabulary,
   teacher-forcing alignment, memory/Adafactor, frozen features, accumulation,
   schedules, tiny overfit, and validation selection.
8. [Image-quality features](learning/image-quality-features.md): observable versus
   privileged information, grayscale, Laplacian sharpness, brightness/contrast,
   histogram tails and percentile thresholds, and feature cost.
9. [Complementarity and the oracle](learning/oracles-and-complementarity.md):
   outcome-relative difficulty, the outcome matrix, routing labels and ties,
   the oracle upper bound, and dominance.
10. [Trustworthy benchmark evidence](learning/benchmark-evidence.md): correlated
    rows and the identity bootstrap, in-sample optimism, sealed holdouts and hash
    commitments, and measuring once to analyze many times.
11. [Vision-language models](learning/vision-language-models.md): vision encoder,
    projector, image tokens, chat templates, zero-shot JSON extraction, greedy
    decoding, strict parsing, contamination, and hallucination.
12. [Routing policies](learning/routing-policies.md): thresholds, CART trees,
    cheap-first cascades, fit/select/test, the one-point objective, oracle
    agreement, and in-sample label bias.
13. [Distributed serving](learning/distributed-serving.md): nodes, the anatomy of
    an HTTPS request, ingress proxies and placement, one clock per measurement,
    queues and percentiles, routed capacity, closed- and open-loop load,
    balancing across unequal GPUs, shedding, fallback, hidden timeouts, and cold
    starts.

The [Phase 3 workshop plan](workshops/phase-3.md) records the learning sequence,
guardrails, delegation history, and review prompts. Foundations and pipeline
construction remain in [04a](../notebooks/04a_ocr_foundations.ipynb) and
[04b](../notebooks/04b_ocr_pipeline.ipynb).

The [Phase 4 workshop plan](workshops/phase-4.md) tracks all executed Donut
workshops. The notebooks include setup, predict-first prompts, guided exercises,
actual outputs, failure analysis, and explicit replay/retraining instructions.

## Where new documentation belongs

| Location | Purpose |
|---|---|
| `phases/phase-N.md` | One delivery record per completed phase: decisions, outputs, checks, limits, next boundary |
| `experiments/` | Method and measured results for a specific experiment, with run IDs and reproduction steps |
| `learning/` | Explanations of concepts and operations that readers can reuse |
| `workshops/` | Learning plans and step-by-step workshop organization |
| `guides/` | Practical setup, API usage, and maintenance instructions |
| `figures/` | Small, repository-tracked figures used by reports |
| `figures/readme/` | The README's illustrations (SVG), drawn by [`readme_figures.py`](../experiments/readme_figures.py) |
| `figures/demo/` | Screenshots of the class demo, used by its guide and the README |

Keep future serving, routing, and OCR-free implementation details in their own
phase work; a directory name is not permission to implement them early. Use
plain names and relative links. Add a document only when it has a distinct
purpose, then link it here and from its phase record.

## Evidence and reproduction conventions

- The experimental contract wins over provisional roadmap or workshop examples.
  Versioned [configurations](../configs/) record actual implementation policies.
- Notebooks retain their executed research snapshots. Reusable source is for
  current execution; historical notebook copies and source hashes explain how
  earlier results were obtained.
- Reports identify the run, input/split boundary, model/settings, timing boundary,
  raw counts, limitations, and reproduction command. Development validation is
  not presented as untouched final test evidence. The test split stayed sealed
  until the authorized one-time comparison.
- The Phase 5 benchmark tables are tracked in `results/` because later phases
  consume them without rerunning models. They cover train/validation only. Test
  records stay in the ignored run directory, committed by hash; see
  [benchmark usage](guides/benchmark-usage.md#the-sealed-test-split).
- The test split was unsealed once, on 2026-12-03, after every routing policy
  was frozen ([unseal record](../results/test/unseal_record.json)). Test-derived
  tables live in `results/test/` and `results/final/`. Anything computed from
  them afterwards is labelled post-test analysis and changes no frozen policy.
- Serving runs write raw per-request records to ignored `outputs/serving/`;
  `experiments/analyze_serving.py` turns them into the tracked
  `results/serving/` tables and `docs/figures/phase7/`.
- The README's illustrations are generated, not hand-edited. Their numbers come
  from `results/final/main_comparison.csv` and `results/serving/`. After any
  change to those tables, rerun
  `PYTHONPATH=src:. .venv/bin/python -m experiments.readme_figures` in the same
  change so the README cannot drift from the evidence. The same goes for the
  class demo's data: rerun
  `PYTHONPATH=src:. .venv/bin/python -m experiments.build_demo`.
- Large weights and raw runs live locally in ignored `checkpoints/` and
  `outputs/` directories. Links to them work only when those artifacts are
  present; a fresh clone does not include trained weights or the MIDV dataset.
- Historical audit manifests hash the files as they existed at that run. Moving
  reports or adding status notes changes current document hashes, not the
  recorded measurements. Do not rewrite old audits to pretend they describe the
  new documentation layout.
- Keep old experiment findings, including negative results and regressions.
  Link subsequent decisions instead of silently replacing historical evidence.
