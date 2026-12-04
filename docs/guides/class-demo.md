# Class demo: the router, replayed

A two-minute, presenter-driven page that shows the pipeline working: one card that
the OCR gets wrong and the router escalates, one card the OCR handles alone, and
eight users loading the system at once. It runs offline in a browser from
[`demo/index.html`](../../demo/index.html): no GPUs, no network, nothing to deploy.

<p align="center"><img src="../figures/demo/escalated.png" width="880" alt="The demo's first scene after the replay: the OCR misread the date of birth as 08-121999, the format check rejected it, the VLM read 08-12-1999, and the clock shows 6.30 s."></p>

## Run it

Open `demo/index.html` in Chrome, Firefox, or Edge (double-click works; it needs no
server). Press <kbd>F</kbd> for full screen. A 1920 × 1080 or 1366 × 768 screen fits
without scrolling.

The page opens in **Brazilian Portuguese**, with the established English terms kept
(gateway, request, router, split, warm-up, p99) and Brazilian number formatting
(`6,30 s`, `US$ 0,28`). Press <kbd>L</kbd> to switch to English and back; the scene is
kept. All on-screen text lives in one table (`T`) in the page's script, so a wording
change is one edit per language.

| Key | Does |
|---|---|
| <kbd>→</kbd>, <kbd>Space</kbd>, or the button | play to the next pause, or go to the next scene |
| <kbd>←</kbd> | restart the scene; at its start, go to the previous scene |
| <kbd>R</kbd> | restart the scene |
| <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> | jump to a scene |
| <kbd>F</kbd> | full screen |
| <kbd>L</kbd> | switch between Portuguese and English |

For rehearsal, `index.html#scene=1&t=0.86` opens a scene frozen at a moment (seconds
of the replay; the race uses replay seconds, which are 4× real seconds). Add
`&lang=en` for English. The screenshots in this guide use English.

## The two-minute script

| Time | Press | Screen | Say |
|---|---|---|---|
| 0:00 | <kbd>→</kbd> | The overexposed card goes to the gateway; OCR on the T4 reads the seven boxes in 0.38 s. The format check stops on the date of birth: `08-121999` is not a real date. | "OCR is fast but not always right. The gateway checks the format of every field." |
| 0:20 | <kbd>→</kbd> | The same image goes to the VLM on the L4; it reads the whole card for 5.3 s while the clock runs; the date comes back as `08-12-1999`. Clock: 6.30 s. | "Only now do we pay for the big model." |
| 0:45 | <kbd>→</kbd> <kbd>→</kbd> | A phone photo: every field passes, the VLM stays grey. Clock: 1.02 s on the same scale. | "That is 92% of cards. They never touch the expensive GPU." |
| 1:05 | <kbd>→</kbd> <kbd>→</kbd> | The race. At 31 s the router has answered all 60 cards; always-VLM has answered 3. It pauses there. | "Same GPUs, same eight users." |
| 1:20 | <kbd>→</kbd> | Always-VLM grinds on to 169 s; its bars are mostly queue. The summary appears. | "Almost the same accuracy, 10.9× the capacity, 9% of the cost." |

## What is real, and what is drawn

Every number comes from the tracked evidence; the page adds no simulation.

| On screen | Source |
|---|---|
| Per-card timings (upload, decode, network, inference, total) | The E3 `cascade-c1` run in [`results/serving/requests.csv`](../../results/serving/requests.csv): one user, so no queueing |
| OCR and VLM readings, per-field correctness | The test benchmark [`results/test/benchmark_test.csv`](../../results/test/benchmark_test.csv); the served workers reproduced these outputs exactly ([parity](../experiments/distributed-serving.md)) |
| The format check and its message | The frozen validator ([`validation.py`](../../src/kyc_router/validation.py)) run on the OCR reading, as the gateway does; the builder asserts it matches the recorded route |
| The race | Every request of E3 `cascade-c8` (60) and `always_expensive-c8` (30), with start, end, queue wait, and inference per hop |
| The summary | [`results/serving/runs.csv`](../../results/serving/runs.csv) and [`results/final/main_comparison.csv`](../../results/final/main_comparison.csv) |

Drawing choices, each a simplification of a recorded number rather than an invented one:

- **Network legs.** Each hop records one round-trip network time; the dot spends half
  of it going out and half coming back.
- **"Moving the image"** is the client-side time not spent inside the gateway. It
  includes the upload and the reply, drawn as one segment at the start.
- **OCR boxes.** OCR really does read the seven field crops one after another
  (batch size 1). The page splits the recorded inference time evenly across them;
  per-field times were not recorded.
- **Race rows.** The load generator does not record which user sent a request; rows
  are reconstructed from the closed loop (each user sends the next card when the
  last answer returns). Warm-up requests were not recorded, so some rows start late.
- **Race card sets.** Both runs replay the same test workload, but the always-VLM run
  stopped at 30 requests (it would have needed over five minutes for 60), so the
  lanes do not contain identical cards. Throughput, p99, and cost are rates and
  percentiles, so they compare fairly.
- **Race speed.** The race plays 4× faster than real time, and says so on screen.

## Rebuild the data

The page reads `demo/data.js` and two card images, all generated:

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.build_demo
```

[`build_demo.py`](../../experiments/build_demo.py) needs the MIDV-2020 images in
`data/raw` to re-render the two cards with the Phase 5 code; it reads no answer-key
value. Rerun it whenever `results/serving/` or `results/test/` change. To show other
cards, change `CARDS` in the script; in `requests.csv`, the `cascade-c1` rows with
`hops` = 2 are the escalated cards.

## Limitations

- It is a replay, not a live system. Showing live traffic would mean redeploying the
  Modal workers; cold starts were never measured (E7 was not run), so a live demo
  could stall on its first request.
- The two cards were chosen for clarity: one escalation that the VLM fixes and one
  photo the OCR reads perfectly. The cascade also escalates cards the VLM gets wrong,
  and lets through OCR answers that are well-formed but wrong; the
  [routing report](../experiments/routing.md) and the
  [failure gallery](../experiments/final-evaluation.md) cover those.
- The card images are mock documents from MIDV-2020, rendered locally and tracked
  for the demo only.
- Fonts are Atkinson Hyperlegible Next and Mono, bundled under the SIL Open Font
  License (`demo/fonts/OFL.txt`).
