# Phase 8 — Final experiments and write-up

**Complete: 2026-12-03.** The frozen routers were compared on the one-time test
evaluation and on the served deployment, then explained by post-test regime,
ablation, and failure analyses. Nothing in this phase changed a frozen policy.

## The final statement

The roadmap asked for a statement of the form *"adaptive routing retained X of
the stronger pipeline's accuracy while reducing expensive-path usage by Y and
changing p95/p99 latency by Z under the tested load."* For contract v2 (OCR
versus the Qwen3-VL-4B VLM) it is:

> Under the tested MIDV-2020 workload, the OCR-first cascade retained **99.2%**
> of the VLM's field accuracy on the sealed test split (96.75% vs 97.50% Macro
> Field EM) while sending **91.6% fewer** requests to the VLM (8.4% vs 100%).
> Served on one T4 and one L4 with eight closed-loop users, it cut **p99 latency
> from 43.2 s to 12.3 s**, served **10.9× the throughput**, and cost **9%** as
> much per request as Always VLM.

Three qualifications belong in the same sentence whenever it is quoted:

- the cascade **failed** the one-point target on validation (92.70% vs 99.68%)
  and passed on test; with 15 identities per split, a sub-point margin is not
  stable;
- on **clean** test cards the VLM is the *weaker* reader (96.19% vs OCR's
  97.14%), because of one Cyrillic-letter error;
- the served numbers come from one node per pool and the first 60 test cards.

Evidence: [routing report](../experiments/routing.md) (test),
[distributed serving](../experiments/distributed-serving.md) (served),
[final evaluation](../experiments/final-evaluation.md) (post-test analysis).

## Main comparison (pair v2, test split, 405 cards)

| Strategy | Macro Field EM (95% CI) | VLM usage | Offline mean latency | Served p99, c = 8 | Served $ / 1,000 |
|---|---:|---:|---:|---:|---:|
| Always OCR | 95.59% (94.2–97.0) | 0% | 296 ms | 3.9 s | 0.21 |
| Always VLM | **97.50%** (95.5–99.3) | 100% | 4,143 ms | 43.2 s | 3.01 |
| Sharpness threshold | 97.28% (95.5–98.9) | 90.4% | 3,758 ms | 43.6 s | 2.63 |
| Learned tree | 96.75% (95.6–98.0) | 30.1% | 1,455 ms | 42.1 s | 0.99 |
| **OCR-first cascade** | 96.75% (95.6–97.9) | **8.4%** | 635 ms | **12.3 s** | 0.28 |
| Load-aware threshold (E4, limit 1, exploratory on test) | 96.19% served on 120 cards (intended no-limit: 97.50%) | 35.0% | — | 7.3 s (open loop, 1.5× VLM overload) | 1.80 |
| Oracle (not deployable) | 99.33% | 24.0% | 1,197 ms | — | — |

Full table, including pair v1 (OCR/Donut, where the cascade beat both
pipelines: 96.47%) and every served concurrency:
[`main_comparison.csv`](../../results/final/main_comparison.csv). The served
columns come from [`runs.csv`](../../results/serving/runs.csv); served accuracy
there is measured on fewer cards and is not the test EM above.

## Deliverables against the roadmap

| [Roadmap](../../PROJECT.md#phase-8--final-experiments-and-write-up) item | Delivered | Evidence |
|---|---|---|
| Main comparisons: Always OCR, Always expensive, threshold, learned, load-aware, oracle | all six, both pairs offline; v2 served | table above, [`main_comparison.csv`](../../results/final/main_comparison.csv) |
| Confidence-aware router (optional) | the cascade escalates on OCR's *validity* checks, the only confidence signal the frozen OCR exposes | [routing](../experiments/routing.md) |
| Ablation: without blur information | v2 tree refit without sharpness | [final evaluation §3](../experiments/final-evaluation.md#3-ablation-no-blur-information) |
| Ablation: without OCR confidence | the tree and threshold use no OCR signal; the cascade uses only OCR validity. Comparing them is this ablation | [main comparison](../../results/final/main_comparison.csv) |
| Does routing help on clean images / under moderate degradation? | per-regime table, both splits | [final evaluation §1](../experiments/final-evaluation.md#1-regimes-where-routing-pays) |
| At which severity do pipelines fail? | onset per family and pipeline | [final evaluation §2](../experiments/final-evaluation.md#2-when-does-each-pipeline-break) |
| How much does routing change p99 under load? | E3 sweep and E4 shedding | [distributed serving](../experiments/distributed-serving.md) |
| Failure analysis: OCR fails/VLM succeeds, reverse, both fail, wrong route | five-panel gallery with selection rules | [final evaluation §5](../experiments/final-evaluation.md#5-failure-gallery) |
| Extra: honest-label ablation | trees fit on validation labels with grouped CV | [final evaluation §4](../experiments/final-evaluation.md#4-ablation-honest-labels) |

## What the evidence says

1. **Routing is worth it mainly as a capacity decision.** The cascade's
   accuracy is close to the VLM's. Its real gain is that 92% of requests never
   touch the slow GPU, so the system serves ten times more traffic with a
   bounded tail.
2. **Image-quality features do not know who is right.** Trees on biased
   labels, on honest labels, and without sharpness all either call the VLM
   often or miss its errors. OCR and the VLM disagree about *content*, as Phase 5
   found for Donut.
3. **The stronger model has its own blind spot.** The VLM writes Cyrillic
   letters into a Latin surname on one test identity. A script validator would
   catch every instance. It is recommended, not measured.
4. **Load-aware shedding is a latency control with an accuracy price.** Under
   1.5× VLM overload a limit of 1 cut p95 from 151 s to 6–7 s, but cost 5.1
   points on validation and 1.3 points on test against the policy's intended
   accuracy. The preregistered rule rejected every limit. The price is the
   accuracy gap between the readers on the incoming traffic, which differed
   fourfold between the splits.

## Learning material

| Document | Concepts used in this phase |
|---|---|
| [Routing policies](../learning/routing-policies.md) | cascade, in-sample labels, the one-point objective, oracle |
| [Distributed serving](../learning/distributed-serving.md) | tails under load, routed capacity, shedding, cost per request |
| [Trustworthy evidence](../learning/benchmark-evidence.md) | sealed test, identity-level bootstrap, post-test analysis |
| [Notebook 08](../../notebooks/08_serving_and_final.ipynb) | the final comparison and regimes from tracked tables |

## Limitations

- 15 test identities from one MIDV-2020 layout. The identity-bootstrap
  intervals of all deployable v2 strategies overlap one another, Always OCR
  and Always VLM included; only the non-deployable oracle separates.
- Everything after the test unseal (2026-12-03T01:29:08Z) is explanation, not
  selection. A router built from these findings (for example a script
  validator in the cascade) would need a new held-out split.
- Served measurements use one node per pool, Modal list prices before region
  multipliers, and short runs (60–120 requests per point).
- The synthetic degradations are single-family. Combined real-world damage
  was seen only through the 15 photographed cards per split.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.analyze_serving   # served tables
PYTHONPATH=src:. .venv/bin/python -m experiments.final_analysis    # results/final, figures/phase8
```

## After this phase

A [class demo](../guides/class-demo.md) replays two single-card requests and the
eight-user race from the recorded E3 runs, for presentations. It reads the tables
above and adds no new measurement or decision.
