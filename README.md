# KYC Router

**Read identity cards with a cheap model when you can, and an expensive one only when you must.**

A hands-on research project. It turns photos of ID cards into structured fields, compares three
ways of reading them, and builds a router that picks one per card. The router is then served as a
small distributed system across two clouds, with every network hop measured.

> **The question:** can choosing the right model for each document keep the accuracy of the
> expensive model while paying mostly for the cheap one?

<p align="center">
  <img src="docs/figures/readme/hero.svg" alt="An ID card goes to OCR first. If OCR's answer is valid (91.6% of cards) it is returned; otherwise the card goes to the vision-language model (8.4%)." width="880">
</p>

**Short answer: mostly yes.** On a sealed test set, the OCR-first router kept **99.2%** of the
expensive model's accuracy while calling it on only **8.4%** of cards. Served to eight users at
once, its slowest requests finished in **12 s instead of 43 s**, at **9%** of the cost per request.
The [limits](#what-the-evidence-does-not-say) are part of the result.

**Contents:** [The problem](#the-problem-in-one-minute) · [The readers](#three-ways-to-read-a-card) ·
[The router](#how-the-router-decides) · [The distributed system](#the-distributed-system) ·
[Results](#results) · [How we got here](#how-the-project-got-here) · [Learn from it](#learn-from-it) ·
[See it run](#see-it-run) · [Run it](#run-it) · [Repository map](#repository-map)

---

## The problem in one minute

Identity verification ("know your customer", **KYC**) starts by reading a card: name, document
number, dates, nationality, sex. This project uses mock Albanian ID cards (no real people) from the
public [MIDV-2020](https://arxiv.org/abs/2107.00396) dataset and asks for **seven fields** per card, each
scored by **exact match**: a field counts only if every character is right.

Readers differ in what they cost:

- a **small OCR model** is fast and cheap but can be fooled by blur, glare, or an unusual name;
- a **large vision-language model** is more accurate but about **14× slower** (4.1 s vs 0.3 s per
  card) and needs a data-centre GPU.

Sending every card to the big model is safe but expensive. Sending every card to the small one is
cheap but loses accuracy. A **router** decides per card. The project measures whether that works,
and what it costs as a real system under load.

## Three ways to read a card

<p align="center">
  <img src="docs/figures/readme/readers.svg" alt="Three readers: OCR reads field crops (95.59% test, 0.3 s), Donut reads the whole card into a tagged sequence (86.77%, 0.5 s), and the VLM follows a JSON instruction (97.50%, 4.1 s)." width="880">
</p>

| Reader | How it works | Learn the idea |
|---|---|---|
| **OCR** (TrOCR, fine-tuned) | Every card is straightened to the same 1084 × 680 canvas, so each field sits in a known box. OCR reads each box separately. | [OCR foundations](docs/learning/OCR.md) · [transformers and decoding](docs/learning/ocr-generation-and-timing.md) |
| **Donut** (fine-tuned) | Reads the whole card at once and writes a tagged sequence such as `<s_surname>…</s_surname>`. It was the first "expensive" path. | [OCR-free reading](docs/learning/ocr-free.md) |
| **VLM** (Qwen3-VL-4B, zero-shot) | A vision-language model: it looks at the image, reads a written instruction ("return the seven fields as JSON"), and answers. It is not trained on our cards. | [Vision-language models](docs/learning/vision-language-models.md) |

Donut never beat OCR, so contract v2 replaced it with the VLM, the first reader that is clearly
more accurate than OCR. All three share one scorer, so their numbers are directly comparable.

## How the router decides

A **policy** is a small frozen rule, stored as JSON, that the gateway evaluates per request. Five
were compared:

| Policy | Looks at | Sends to the VLM when… | Test accuracy | Cards to VLM |
|---|---|---|---:|---:|
| Always OCR | nothing | never | 95.59% | 0% |
| Sharpness threshold | how blurry the image is | the image is blurrier than a threshold | 97.28% | 90.4% |
| Decision tree | 5 image-quality features | a small learned tree says so | 96.75% | 30.1% |
| **OCR-first cascade** | **OCR's own answer** | **OCR's answer fails its format or date rules** | **96.75%** | **8.4%** |
| Always VLM | nothing | always | 97.50% | 100% |
| *Oracle (not deployable)* | *the right answer* | *only when it helps* | *99.33%* | *24.0%* |

The policies were **fit on training cards, chosen on validation cards by a rule written in advance,
frozen by hash, and only then tested once** on cards no one had looked at. The cascade wins not
because it sees the image better, but because it asks a better question: "did the cheap answer make
sense?" Image-quality features turned out to say little about *which* reader is right.
[Routing concepts](docs/learning/routing-policies.md) · [full results](docs/experiments/routing.md)

## The distributed system

The router runs as four separate programs on separate machines, talking over HTTPS:

<p align="center">
  <img src="docs/figures/readme/architecture.svg" alt="A load generator and a gateway on E2B CPU sandboxes in Virginia; the gateway calls an OCR worker on a Modal T4, a VLM worker on a Modal L4, and in one experiment a second VLM worker on an A10G, through Modal's edge proxy." width="880">
</p>

- **Load generator** (E2B CPU sandbox) plays the users. It sends test cards either from a fixed
  number of users or as random Poisson arrivals, and measures what a user would wait.
- **Gateway** (E2B CPU sandbox) decodes the image, computes five quality features, applies the
  policy, picks a worker, and falls back to OCR if the VLM fails.
- **Workers** (Modal GPUs) each hold one model behind an explicit queue, so waiting time is
  measured separately from model time.

**Why split it up?** The two models need different hardware: a small GPU reads crops well, while
the VLM needs a 24 GB GPU. Separate pools can be sized independently, and a dead VLM node should
degrade answers, not stop the service. The cost is that every hop adds time and a new way to fail,
so every hop is measured. [Distributed-systems concepts](docs/learning/distributed-serving.md)

### Where one request's time goes

<p align="center">
  <img src="docs/figures/readme/request-anatomy.svg" alt="Stacked bars: an OCR request is 973 ms, of which 500 ms is upload and 345 ms is inference; a VLM request is 6,052 ms, dominated by 5,149 ms of inference." width="880">
</p>

Each duration is measured on **one machine's clock**. Network time is the gateway's call time
minus the worker's own handling time, so clock differences between machines never enter.

## Results

<p align="center">
  <img src="docs/figures/readme/results.svg" alt="Small multiples: test accuracy with confidence intervals, share of cards sent to the VLM, served p99 latency, and cost per 1,000 requests for Always OCR, the cascade, and Always VLM." width="880">
</p>

What the experiments showed, in order of the questions they answered:

1. **The VLM is the better reader overall**, at 97.50% vs 95.59% for OCR on test. But on *clean*
   test cards it is slightly worse, because it writes Cyrillic letters into one Latin surname
   (`Gacafери`). It looks right to a person and fails exact match.
   [VLM benchmark](docs/experiments/vlm-benchmark.md)
2. **The cascade is the practical router.** It is within one point of Always VLM on test and
   uses the VLM on one card in twelve. [Routing](docs/experiments/routing.md)
3. **Placement is part of performance.** One GPU with no region pin landed in Asia and added
   ≈ 0.5 s to every request. Pinned, the gateway-to-worker hop costs 35–63 ms.
4. **Queues, not models, set the tail.** Each GPU saturates at its own ceiling. A router's
   capacity is the VLM's capacity divided by the share of cards it sends there.
5. **Shedding load trades accuracy for latency.** Diverting to OCR when the VLM is busy cut p95
   from 151 s to 6 s under overload, but cost more than the one-point accuracy budget, so it was
   rejected.
6. **Every hop has a timeout, including ones you did not set.** Modal's 150 s endpoint limit
   silently turned overloaded VLM requests into OCR answers.
7. **Balance by "least busy", not by turns.** With one fast and one slow GPU, least-outstanding
   balancing cut p95 by 45%. [Serving report](docs/experiments/distributed-serving.md)

The final statement, with its qualifications, is in the
[Phase 8 record](docs/phases/phase-8.md). The post-test regime, ablation, and failure-gallery
analysis is in the [final evaluation](docs/experiments/final-evaluation.md).

### What the evidence does not say

- The test set has **15 identities** from one card layout, and its confidence intervals overlap.
- The cascade **missed its accuracy target on the validation split** and passed only on test.
- Serving used **one GPU per pool** (two in one experiment) and short runs of 30–120 requests.
- Two planned experiments (**node failure, cold start**) were not run after idle GPUs used up the
  cloud credit. [What happened](docs/experiments/distributed-serving.md#e6-and-e7--not-run)

## How the project got here

<p align="center">
  <img src="docs/figures/readme/trajectory.svg" alt="Timeline of phases 0 to 8." width="880">
</p>

| Phase | What it delivered | Record |
|---|---|---|
| 0–1 | The experiment contract, then a tour of MIDV-2020 and the choice of document | [design](EXPERIMENT_DESIGN.md) · [notebook 01](notebooks/01_explore_midv.ipynb) |
| 2 | Rectification: every card straightened to one canvas, plus controlled damage | [phase 2](docs/phases/phase-2.md) |
| 3 | OCR, fine-tuned from 66.19% to 92.38% of validation fields | [phase 3](docs/phases/phase-3.md) |
| 4 | Donut, the OCR-free reader: 91.90%, close to but below OCR | [phase 4](docs/phases/phase-4.md) |
| 5 | A 2,700-image benchmark of clean, damaged, and photographed cards, with the oracle bound | [phase 5](docs/phases/phase-5.md) |
| 5b | The VLM: 99.68% of validation fields with no training | [phase 5b](docs/phases/phase-5b.md) |
| 6 | Routers fit, frozen, and tested once | [phase 6](docs/phases/phase-6.md) |
| 7 | The distributed system and its measurements | [phase 7](docs/phases/phase-7.md) |
| 8 | The final comparison, ablations, and failure gallery | [phase 8](docs/phases/phase-8.md) |

Old results are never rewritten. When a later phase changed a decision, it added a new record and
linked the old one, so the path, including the dead ends, stays visible.

## Learn from it

Every concept the project uses has a short explanation tied to a real example from this repository.

| Topic | Read |
|---|---|
| Reading text from images | [OCR foundations](docs/learning/OCR.md) · [transformers, patches, decoding, GPU timing](docs/learning/ocr-generation-and-timing.md) · [OCR-free reading](docs/learning/ocr-free.md) · [vision-language models](docs/learning/vision-language-models.md) |
| Training and measuring | [fine-tuning](docs/learning/ocr-finetuning.md) · [Donut training](docs/learning/donut-training.md) · [exact match and CER](docs/learning/ocr-evaluation.md) · [resource profiling](docs/learning/ocr-resource-profiling.md) |
| Benchmarks you can trust | [image-quality features](docs/learning/image-quality-features.md) · [oracles and complementarity](docs/learning/oracles-and-complementarity.md) · [sealed test sets and bootstraps](docs/learning/benchmark-evidence.md) |
| Routing and systems | [routing policies](docs/learning/routing-policies.md) · [distributed serving: hops, queues, tails, shedding, balancing](docs/learning/distributed-serving.md) |

The [notebooks](notebooks/) are step-by-step workshops with predictions to make before each
result. Notebooks [07](notebooks/07_vlm_and_routing.ipynb) and
[08](notebooks/08_serving_and_final.ipynb) read only tracked tables, so they run on a laptop with no
GPU, dataset, or cloud account.

## See it run

[`demo/index.html`](demo/index.html) is a two-minute presentation that replays recorded requests
from the served system at their real speed. One card is escalated because the OCR misread its date
of birth. One phone photo is answered by OCR alone in 1.0 s. Then eight users load the router and
an always-VLM system on the same GPUs. Open the file in a browser; it needs no GPU, server, or
network. The [demo guide](docs/guides/class-demo.md) has the script and says exactly which parts
are recorded and which are drawn.

<p align="center">
  <img src="docs/figures/demo/escalated.png" alt="The demo after replaying one request: OCR read the date of birth as 08-121999, the format check rejected it, the VLM on an L4 GPU read 08-12-1999, and the request took 6.30 s." width="880">
</p>

## Run it

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[research,routing]"
PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests   # 97 tests, CPU only, no dataset needed
# re-execute the results workshop; open it in Jupyter or VS Code to explore
PYTHONPATH=src:. .venv/bin/python -m experiments.execute_notebook notebooks/08_serving_and_final.ipynb
```

- Read cards with the trained models: [OCR guide](docs/guides/ocr-usage.md) ·
  [Donut guide](docs/guides/donut-usage.md). The MIDV-2020 images and checkpoints are local and
  not tracked.
- Reproduce the benchmark: [benchmark guide](docs/guides/benchmark-usage.md).
- Run the VLM and the distributed system on cloud GPUs: [Modal guide](docs/guides/modal-usage.md).
  It includes how not to leave GPUs billing overnight.

## Repository map

```text
src/kyc_router/   reusable code: geometry, OCR, Donut, VLM, quality features, routing, serving/
experiments/      one script per research step (fit, benchmark, serve, analyze, draw figures)
configs/          every frozen decision: models, prompts, policies, preregistrations, prices
results/          tracked tables: benchmark, routing, test, serving, final
notebooks/        executed workshops 01–08
demo/             the class demo: one offline page replaying recorded requests
docs/             phases/ (what each phase delivered), experiments/ (full reports),
                  learning/ (concepts), guides/ (how to run), figures/
```

Start with the [documentation map](docs/README.md), the [architecture](docs/architecture.md), or
the [roadmap](PROJECT.md). The README illustrations are drawn by
[`experiments/readme_figures.py`](experiments/readme_figures.py) from the tracked results tables,
so they change only when the evidence does.

---

A research prototype for learning, not a production identity-verification service.
