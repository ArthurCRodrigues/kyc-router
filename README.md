# KYC Router

Document recognition and adaptive routing, built as a hands-on research project
on consumer hardware.

> Can choosing the right model for each document preserve accuracy while
> reducing processing cost?

## The idea

Turn identity-card images into structured names, numbers, and dates. Compare two
extraction paths, then find out when choosing between them is worthwhile.

- **OCR — built:** recognize text in known field crops.
- **OCR-free — built:** read the whole card with the
  [trained Donut path](docs/guides/donut-usage.md), retaining structured failures.
- **Benchmark — built:** both paths on 2,700 clean, degraded, and photographed
  cards, with the [oracle routing bound](docs/experiments/degradation-benchmark.md).
- **A stronger reader — built:** a zero-shot vision-language model
  ([Qwen3-VL-4B](docs/experiments/vlm-benchmark.md)) that beats OCR, at about
  4 s per card on a data-centre GPU.
- **Routing — built:** frozen policies that decide per card whether the slow,
  accurate reader is worth calling ([routing report](docs/experiments/routing.md)).
- **Distributed serving — built:** a gateway, OCR and VLM workers, and a load
  generator on four machines across two clouds, timed hop by hop
  ([serving report](docs/experiments/distributed-serving.md)).

## Built to learn, not just to run

| Resource | What you'll find |
|---|---|
| [Notebook workshops](notebooks/) | Step-by-step code, experiments, decisions, and observations. |
| [OCR foundations](docs/learning/OCR.md) | Recognition strategies and how TrOCR reads text. |
| [Transformers and generation](docs/learning/ocr-generation-and-timing.md) | Image patches, attention, decoding, and GPU timing. |
| [Evaluation](docs/learning/ocr-evaluation.md) | Exact Match, character errors, and interpreting results. |
| [Fine-tuning](docs/learning/ocr-finetuning.md) | Training labels, loss, gradients, and checkpoint selection. |
| [Resource profiling](docs/learning/ocr-resource-profiling.md) | CPU/GPU transfers, caches, memory, and queues. |
| [OCR-free extraction](docs/learning/ocr-free.md) | Whole-image generation, structured targets, and Phase 4 training concepts. |
| [Donut training](docs/learning/donut-training.md) | Target grammar, teacher forcing, memory/Adafactor, frozen features, and selection. |
| [Image-quality features](docs/learning/image-quality-features.md) | What a router may see: sharpness, brightness, contrast, clipping, and their traps. |
| [Complementarity and the oracle](docs/learning/oracles-and-complementarity.md) | Outcome matrices, routing labels, and the perfect-router upper bound. |
| [Trustworthy evidence](docs/learning/benchmark-evidence.md) | Correlated rows, in-sample optimism, sealed test sets, and cluster bootstraps. |
| [Vision-language models](docs/learning/vision-language-models.md) | How a VLM reads a card from a prompt, and why zero-shot can beat fine-tuned OCR. |
| [Routing policies](docs/learning/routing-policies.md) | Thresholds, decision trees, cascades, the one-point objective, and biased labels. |
| [Distributed serving](docs/learning/distributed-serving.md) | Nodes, hops, placement, queues, tails, shedding, balancing, failures, and cold starts. |

## Current milestone

The OCR path is complete, with fine-tuned weights, resource experiments, and a
[tested Python package](src/kyc_router/).

**Validation field accuracy: 66.19% → 92.38% after fine-tuning.**
That's 194/210 fields across 15 identities and one MIDV-2020 layout.
[Results, failures, and tradeoffs →](docs/phases/phase-3.md)

**Phase 4 is complete:** all A–D workshops executed, Donut fine-tuned and frozen,
and a reusable pipeline verified against the research output.

| Fixed path | Validation correct fields | Macro Field EM |
|---|---:|---:|
| OCR | 194/210 | 92.38% |
| Donut | 193/210 | 91.90% |

Donut has lower character error and higher measured latency. The
[comparison](docs/experiments/ocr-donut-comparison.md) retains failures, timings,
resource compromises, and limits. [Phase 4 delivery →](docs/phases/phase-4.md)

**Phase 5 is complete:** both paths ran on every clean, degraded, and photographed
card. On unseen validation identities:

| Strategy | Macro Field EM | Donut usage |
|---|---:|---:|
| Always OCR | 90.81% | 0% |
| Always Donut | 88.64% | 100% |
| Oracle (perfect router, not deployable) | 95.79% | 27.9% |

There is room for routing, but most of it comes from *what* a card says, not how
damaged it looks. [Benchmark report →](docs/experiments/degradation-benchmark.md)

**Phases 5b–8 are complete (contract v2).** A vision-language model became the
expensive path, routers were frozen before the test split was opened once, and
the router was served as a distributed system. On the sealed test split
(405 cards, 15 unseen identities):

| Strategy | Macro Field EM | VLM usage | Served p99, 8 users | Served cost / 1,000 requests |
|---|---:|---:|---:|---:|
| Always OCR | 95.59% | 0% | 3.9 s | $0.21 |
| Always VLM | 97.50% | 100% | 43.2 s | $3.01 |
| **OCR-first cascade** | **96.75%** | **8.4%** | **12.3 s** | **$0.28** |

The cascade keeps 99.2% of the VLM's accuracy with 92% fewer VLM calls, and
served ten times the throughput of Always VLM. It missed its target on the
validation split, and on clean cards the VLM is the weaker reader.
[Final write-up →](docs/phases/phase-8.md)

## Explore

[Roadmap](PROJECT.md) · [Architecture](docs/architecture.md) ·
[Run the OCR pipeline](docs/guides/ocr-usage.md) · [Use Modal](docs/guides/modal-usage.md) ·
[All documentation](docs/README.md)

A research prototype, not a production identity-verification service.
