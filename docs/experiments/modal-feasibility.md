# Modal feasibility: can a remote GPU serve the frozen pipelines exactly?

**Run:** `outputs/modal_feasibility/20261202T232817970079Z` (2026-12-02).
**Script:** [`experiments/modal_feasibility.py`](../../experiments/modal_feasibility.py).
**Contract:** this probe preceded and motivated [contract v2](../../EXPERIMENT_DESIGN.md#22-contract-version-2-2026-12-02).

## Question

Before designing distributed worker nodes on Modal, three things had to be true:

1. A remote container can load the frozen `ocr_v1` and `donut_v1` checkpoints
   with their manifest hashes verified.
2. On the same pixels it reproduces the Phase 5 outputs **exactly**, so remote
   evidence can be compared with local evidence.
3. Its inference and round-trip latency are known, including the network.

## Setup

| Item | Value |
|---|---|
| Observations | 24 validation observations, seeded sample (seed 2026) of the Phase 5 plan; 3 clean warm-ups excluded |
| Reference | Phase 5 run `20261127T113305588897Z` (GTX 1650) |
| Remote | Modal, 1 × Tesla T4 (compute capability 7.5), Python 3.13.18, torch 2.14.1+cu130, CUDA 13.0, transformers 5.19.0 |
| Weights | Modal volume `kyc-router-checkpoints`; manifest SHA-256 checks passed on load |
| Transport | Rendered locally with the Phase 5 code, checked against the Phase 5 pixel hash, sent as lossless PNG through Modal's `.remote()` call |
| Timing | Inference: GPU-synchronized, inside the container. Handler: decode + both pipelines. Round trip: client-side, includes upload and Modal's call path |

The test split was not touched.

## Results

**Parity: 24/24 on every check.** Every image arrived byte-identical, and for
both pipelines every raw field and every generated token ID matched Phase 5.

| Median per observation | Modal T4 | Phase 5 GTX 1650 |
|---|---:|---:|
| OCR inference | 309 ms | 283 ms |
| Donut inference | 322 ms | 482 ms |
| Handler (decode + OCR + Donut) | 690 ms | — |
| Client round trip | 1,150 ms | — |
| PNG payload | 1.26 MB | — |

| One-off cost | Value |
|---|---:|
| First call including cold start | 31.1 s |
| Model loading inside that | 11.8 s |
| Peak CUDA allocation (both models resident) | 1,380 MiB |

## Interpretation

- **Remote results are trustworthy evidence.** Identical tokens on a different GPU
  model, CUDA build, and Python version mean that later remote runs can be
  joined with Phase 5 rows without a "different hardware changed the answer"
  caveat, *for these two models*. Parity has to be checked again for any new
  model.
- **Donut is 1.5× faster on the T4; OCR is not faster.** OCR runs seven short
  generations per card, so fixed per-call overheads dominate. Donut runs one
  long generation that benefits from the T4's memory bandwidth.
- **The network is now the largest single cost.** About 460 ms of the 1,150 ms
  round trip is neither model: it is uploading a lossless 1.26 MB image from a
  home connection plus Modal's call path. That made network measurement a
  first-class part of the serving experiments ([distributed serving](distributed-serving.md)).
- **Cold starts must be kept out of latency results.** 31 s is about 45× a warm
  request, so serving experiments pin warm nodes and report cold starts separately.

## Decision

Modal GPUs are adopted for worker nodes and for the larger vision-language model
(contract 22.3 and 22.6). Remote experiments must re-check parity, and the
network must be measured explicitly.

## Limitations

24 observations from one session; latency medians only; a single T4 in an
unrecorded region; round trip measured from one home connection.

## Reproduce

```bash
PYTHONPATH=src:. .venv/bin/modal run -m experiments.modal_feasibility
```

Setup and volumes: [Modal usage guide](../guides/modal-usage.md).
