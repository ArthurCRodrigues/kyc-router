# Distributed serving: the router as a system of nodes (Phase 7)

**Runs (2026-12-03):** sessions under `outputs/serving/` (ignored raw records):
`smoke`, `e0-network`, `e1-wire`, `e3-concurrency`, `e4-shedding`,
`e4-shedding-test`, `e5-balancing` (E6 and E7 were preregistered but not run).
**Preregistration:** [`configs/serving_experiments_v1.json`](../../configs/serving_experiments_v1.json),
written before any E3–E6 load run. **Prices:** [`configs/serving_prices_v1.json`](../../configs/serving_prices_v1.json).
**Contract:** [22.6](../../EXPERIMENT_DESIGN.md#226-serving-contract).
**Code:** nodes in [`src/kyc_router/serving/`](../../src/kyc_router/serving/);
launchers [`serving_workers.py`](../../experiments/serving_workers.py) (Modal GPUs),
[`serving_cluster.py`](../../experiments/serving_cluster.py) (E2B CPU nodes),
[`serving_sweep.py`](../../experiments/serving_sweep.py) (one experiment at a time),
[`loadgen.py`](../../experiments/loadgen.py), [`cold_start.py`](../../experiments/cold_start.py);
analysis [`analyze_serving.py`](../../experiments/analyze_serving.py) →
[`results/serving/`](../../results/serving/), [`docs/figures/phase7/`](../figures/phase7/).
**Concepts:** [distributed serving](../learning/distributed-serving.md).
**Executed analysis:** [notebook 08](../../notebooks/08_serving_and_final.ipynb).

## Question

Phase 6 froze routing policies offline. This phase runs them as a real
distributed system and asks what the offline numbers leave out:

1. What does each network hop cost, and what decides it?
2. How do latency, throughput, and cost change with load for each policy?
3. Can load-aware shedding protect the tail, and at what accuracy?
4. How should work be balanced across unequal GPUs, and what happens when a
   node dies?
5. How long does a stopped node take to serve again?

## Topology

```text
load generator ──HTTPS, E2B ingress──▶ gateway ──HTTPS, Modal edge──▶ OCR worker   (cheap pool)
 E2B sandbox                           E2B sandbox                   Modal T4
 4 vCPU / 4 GiB, Ashburn (AWS)         4 vCPU / 4 GiB, Ashburn       └▶ VLM worker (expensive pool)
                                       decode, 5 features,              Modal L4
                                       policy, balancer, shedding,
                                       cascade, fallback
```

| Node | Provider / hardware | Placement (measured) | Software |
|---|---|---|---|
| load generator | E2B sandbox, template `cc-kyc-node` | Ashburn, Virginia (AWS AS14618) | Python 3.13.18, [`loadgen.py`](../../experiments/loadgen.py) |
| gateway | E2B sandbox, same template | Ashburn, Virginia | one uvicorn process, [`gateway.py`](../../src/kyc_router/serving/gateway.py) |
| `ocr_a` | Modal, Tesla T4, 1 container (min = max = 1) | `us-east` | frozen `ocr_v1` behind [`worker.py`](../../src/kyc_router/serving/worker.py) |
| `vlm_a` | Modal, NVIDIA L4, 1 container (min = max = 1) | `us-central` | frozen `vlm_v1` |
| `vlm_x` (E5 only) | Modal, A10G requested (reports `NVIDIA A10`), 1 container | `us-west` | frozen `vlm_v1` |

Placement was read from inside each worker (`MODAL_REGION` in its `/stats`
node label, saved as `outputs/serving/e0-network/worker-stats.json`) and from
`ipinfo` on the E2B nodes. Every served response also carries the node label.
Every request carries a shared worker token; the
client→gateway hop carries E2B's traffic token. Images travel as lossless PNG
(level 1). The load workload is the test split's 405 observations in a fixed
seed-2026 order (E1 and the E4 selection use the validation split the same
way), rendered on Modal and pixel-hash checked
([`build_workload.py`](../../experiments/build_workload.py)).

### Deviations from the preregistration

- **VLM region.** The preregistration says `us-east` for every worker. No L4
  was schedulable in `us-east` for over 13 minutes, so the app was redeployed
  with the `us` region group. The OCR worker stayed in `us-east`; the VLM
  worker landed in `us-central`. Every E3–E5 run used that placement.
- **E4 test confirmation** added one exploratory run (limit 1) beyond the
  preregistered pair; it is labelled exploratory and chooses nothing.
- **E5's A10G** was placed in `us-west` by the same `us` pin.
- **E6 and E7 were not run** (budget; see [below](#e6-and-e7--not-run)).
  Contract 22.6 asks for cold starts to be measured separately; for the serving
  nodes they were not.
- **`vlm_b`**, a second L4 listed in the preregistered topology, was never
  deployed. No experiment that ran needed it (E5 uses `vlm_a` + `vlm_x`, as specified).

Experiment E2 does not exist (the numbering skips it in the preregistration).

## Parity: the served system gives the benchmark's answers

Every successful response was compared with the benchmark record of the same
observation and pipeline (contract 22.6). Across E1, E3, and E4,
**2,079 of 2,080 compared responses were identical** to the benchmark (counts
per run in [`runs.csv`](../../results/serving/runs.csv), columns
`parity_compared` and `parity_identical`). E5 is reported separately below
because it adds a different GPU.

The single difference is one OCR answer in `e4-shedding/sharpness-limit-1`:
the T4 read the surname of `alb_id/10/template/jpeg/3` (JPEG quality 10) as
`Aliu`, where the benchmark run on the local GPU had read `Alium`. `Aliu` is
the correct name (the VLM reads it too). A different GPU can round a near-tie
between two tokens differently, and a heavily compressed crop makes near-ties
more likely. The cause was not investigated further.

Served accuracy in this report is therefore computed from the benchmark's
per-card correctness for the pipeline that answered each request. Apart from
this one field (0.12 points in one run, too small to affect the E4 decision),
that equals scoring the served text itself, and any latency change is purely
systems behavior.

## E0 — network: what each hop costs

### Placement before pinning (smoke run, historical)

The first OCR deployment had no region pin. Its URL said `us-east`, but the
container reported `ap-southeast`. The same code, model, and card then cost:

| Run | OCR container | Gateway→worker network (median) | Client p50 |
|---|---|---:|---:|
| `smoke/ocr-c1` | ap-southeast | 510 ms | 1,498 ms |
| `smoke/ocr-c1-useast` | us-east | 75 ms | 1,004 ms |

These runs predate the preregistration and are kept as the record of *why* the
workers are pinned.

### Probes on the experiment deployment

`/echo` endpoints read the body and answer without touching a model, so a probe
measures transport only (`e0-network/probe-main`, 20 repeats per size, first
repeat of each connection excluded):

| Hop | 0 B | 100 kB | 1 MB | 2 MB |
|---|---:|---:|---:|---:|
| client → gateway (E2B ingress) | 130 ms | 322 ms | 503 ms | 562 ms |
| gateway → OCR worker (us-east) | 39 ms | 37 ms | 35 ms | 36 ms |
| gateway → VLM worker (us-central) | 54 ms | 57 ms | 63 ms | 62 ms |

`curl` timing of a `/stats` call separates the stages (median of 5):

| From gateway to | DNS | TCP connect | TLS | Wait for first byte | Total |
|---|---:|---:|---:|---:|---:|
| OCR worker | 7 ms | 0.2 ms | 13 ms | 34 ms | 61 ms |
| VLM worker | 20 ms | 0.2 ms | 13 ms | 55 ms | 98 ms |
| *client → gateway* | 22 ms | 0.2 ms | 11 ms | 128 ms | 165 ms |

![Network probes](../figures/phase7/network_probes.png)

- **Every TCP handshake ends at an edge proxy in the same data center**
  (0.2 ms). The cost is behind the proxy: the first-byte wait is the
  proxy-to-container path. us-central adds ≈ 20 ms, one Virginia–Iowa round
  trip.
- **The gateway→worker hop is latency-bound, not bandwidth-bound**: 2 MB costs
  the same as 0 B to the OCR worker. Modal's edge-to-container link is fast.
- **The E2B ingress is the slow hop.** An empty request costs 130 ms, and a
  1 MB upload ≈ 500 ms even though both sandboxes are in Ashburn. Payload size
  matters here and almost nowhere else.

## E1 — wire encoding: is compression worth it?

The same 40 validation cards, closed loop c = 1, Always OCR, six lossless
encodings (`e1-wire`). Every response was identical to the benchmark (40/40 per
encoding).

| Encoding | Median bytes | Client encode | Ingress upload | Gateway decode | Client p50 | Encode + p50 |
|---|---:|---:|---:|---:|---:|---:|
| raw | 2.21 MB | 0.4 ms | 566 ms | 0.5 ms | 1,011 ms | **1,012 ms** |
| zlib | 1.37 MB | 33 ms | 503 ms | 11 ms | 952 ms | **985 ms** |
| PNG 1 | 1.00 MB | 38 ms | 504 ms | 19 ms | 995 ms | 1,033 ms |
| PNG 3 | 0.95 MB | 58 ms | 507 ms | 18 ms | 1,005 ms | 1,063 ms |
| PNG 9 | 0.89 MB | 323 ms | 460 ms | 17 ms | 955 ms | 1,278 ms |
| WebP lossless | 0.64 MB | 256 ms | 453 ms | 13 ms | 909 ms | 1,165 ms |

![Wire encodings](../figures/phase7/wire_encodings.png)

Shrinking the payload 3.4× (raw → WebP) saves only ≈ 110 ms of upload, because
the ingress cost is mostly per request, not per byte. The slow encoders spend
more than that on the client. **Cheap compression (zlib, PNG 1) and no
compression are within 50 ms of each other; expensive compression loses.** The
workload stays PNG 1, as preregistered: it is lossless, standard, and within
the noise of the best choice. The decode happens twice (gateway for features,
worker for inference), about 40 ms in total for PNG.

## E3 — policies under closed-loop load

Five frozen v2 policies, closed loop at c = 1, 2, 4, 8 users, one OCR node and
one VLM node. Each point measured 60 requests after 4 warm-ups; Always VLM
measured 30 after 2 (one L4 serves ≈ 0.19 requests/s). All runs used the same
cards in the same order, so every policy saw the first 60 test cards (Always VLM
the first 30). 0 errors in 1,080 measured requests.

| Policy | VLM share | Served EM | c | p50 | p95 | p99 | Throughput | OCR util. | VLM util. | $ / 1,000 req. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always OCR | 0% | 95.00% | 1 | 0.97 s | 1.03 s | 1.05 s | 1.06/s | 39% | 0% | 0.50 |
| | | | 4 | 1.45 s | 1.48 s | 1.49 s | **2.63/s** | 95% | 0% | **0.20** |
| | | | 8 | 2.90 s | 3.02 s | 3.91 s | 2.52/s | 92% | 0% | 0.21 |
| **Cascade** | 6.7% | 95.71% | 1 | 1.00 s | 6.30 s | 6.44 s | 0.75/s | 29% | 26% | 0.72 |
| | | | 4 | 1.30 s | 6.62 s | 10.36 s | **1.96/s** | 77% | 69% | **0.27** |
| | | | 8 | 2.53 s | 8.63 s | 12.25 s | 1.94/s | 73% | 69% | 0.28 |
| Tree | 33.3% | 96.90% | 1 | 1.05 s | 6.20 s | 6.23 s | 0.38/s | 10% | 66% | 1.42 |
| | | | 8 | 1.38 s | 41.36 s | 42.06 s | 0.54/s | 13% | 95% | 0.99 |
| Threshold | 86.7% | 97.86% | 1 | 5.82 s | 6.05 s | 6.25 s | 0.19/s | 1% | 87% | 2.79 |
| | | | 8 | 42.69 s | 43.53 s | 43.61 s | 0.20/s | 1% | 94% | 2.63 |
| Always VLM | 100% | 98.57%* | 1 | 6.05 s | 6.29 s | 6.49 s | 0.17/s | 0% | 86% | 3.23 |
| | | | 8 | 41.85 s | 43.19 s | 43.20 s | 0.18/s | 0% | 93% | 3.01 |

\*first 30 cards only. Full table, including c = 2 and per-component medians:
[`runs.csv`](../../results/serving/runs.csv). Cost is list price for the whole
deployment (T4 + L4 + two E2B nodes, $1.92/h) over the measured window divided
by requests served, idle capacity included and before Modal's region
multiplier for pinned functions (1.25–1.75×, [prices](../../configs/serving_prices_v1.json)).

![Concurrency sweep](../figures/phase7/concurrency_sweep.png)

### What one request is made of (c = 1, medians)

| Component | Always OCR | Always VLM |
|---|---:|---:|
| upload through E2B ingress (+ response) | 500 ms | 501 ms |
| gateway decode + features | 25 ms | 27 ms |
| gateway → worker network | 62 ms | 361 ms |
| worker decode | 24 ms | 27 ms |
| queue wait | 0 ms | 0 ms |
| inference | 345 ms | 5,149 ms |
| **client end-to-end** | **973 ms** | **6,052 ms** |

**For OCR, the network costs more than the model.** The ingress upload alone
is 1.4× OCR inference, and everything except inference is about 65% of the
request. For the VLM, everything except inference is about 15%. A request routed to the cheap
path still pays the full transport cost, so routing saves GPU time much more
than it saves latency.

The VLM ran slower here than in the benchmark (5,149 ms versus 3,984 ms
median inference) on a different L4 host, as the
[selection report](vlm-selection.md) also saw between hosts.
Its network time also varied by run: about 140 ms in the threshold and cascade
runs and 300–400 ms in the Always VLM runs. A probe with 6 s idle gaps between
1 MB uploads (`e0-network/probe-idle6s`) cost only 76 ms to the VLM worker, so
idle-connection effects such as TCP slow-start restart do not explain it. The
cause is unexplained; it is at most 7% of a VLM request.

### Reading the sweep

1. **Each pool saturates at its own ceiling.** OCR peaks at ≈ 2.6 requests/s
   (95% utilization at c = 4); the L4 at ≈ 0.19/s. Past saturation, extra users
   only queue: Always VLM's p50 doubles with every doubling of c (6 → 10 → 21 →
   42 s), and the measured VLM queue wait at c = 8 is 35.6 s of 41.8 s.
2. **A routed system's capacity is the expensive capacity divided by the
   expensive share.** The tree sends 33% of cards to the VLM, so it saturates
   at 0.19 / 0.33 ≈ 0.57 requests/s (measured 0.54). The cascade sends 6.7%
   and peaks at 1.96/s, where OCR (77%) and the VLM (69%) are both busy.
3. **Routing splits the latency distribution in two.** Tree and cascade
   medians stay near OCR's (≈ 1 s), but p95 follows the VLM path. For the tree
   at c = 8 that is 41 s; for the cascade only 8.6 s, because so few requests
   reach the VLM queue that it rarely builds up.
4. **Little's law, with an edge effect.** Throughput × mean latency should
   equal c. It does at c = 1 (1.00 for every policy) and falls to 0.76–0.91 × c
   at c = 8. The measured window is short (60 requests): it starts while warm-up
   requests are still finishing, and it ends while users drain, so fewer than c
   requests are in flight at both edges. The deviation grows with c / requests,
   as expected, rather than pointing at a measurement error
   ([notebook 08](../../notebooks/08_serving_and_final.ipynb)).

![Served accuracy against VLM share and p99](../figures/phase7/served_tradeoffs.png)

### The served trade-off

| At the best throughput point | Served EM (60 cards) | Offline test EM (405 cards) | Throughput | p99 | $ / 1,000 |
|---|---:|---:|---:|---:|---:|
| Always OCR (c = 4) | 95.00% | 95.59% | 2.63/s | 1.5 s | 0.20 |
| Cascade (c = 4) | 95.71% | 96.75% | 1.96/s | 10.4 s | 0.27 |
| Tree (c = 8) | 96.90% | 96.75% | 0.54/s | 42.1 s | 0.99 |
| Threshold (c = 2) | 97.86% | 97.28% | 0.22/s | 10.9 s | 2.49 |
| Always VLM (c = 2) | 98.57%* | 97.50% | 0.19/s | 10.7 s | 2.88 |

Compared with Always VLM, the **cascade serves 10× the throughput at 9% of the
cost per request**, within the one-point accuracy target on the full test split.
The tree buys about the same accuracy as the cascade at 3.6× its cost and a far
worse tail. On this deployment it is dominated.

## E4 — load-aware shedding under overload

**Setup (preregistered).** The policy is the non-fixed v2 policy with the
highest served accuracy in E3: the **sharpness threshold** (97.86%). Arrivals
are open-loop Poisson at

```text
rate = 1.5 × μ_VLM / validation VLM share = 1.5 × 0.192 / 0.899 = 0.320 requests/s
```

(μ_VLM = 1 / 5,211 ms, the median VLM service time in E3; the OCR cap, 80% of
2.77/s, did not bind). The VLM therefore receives about 1.5× what it can
serve, and without shedding its queue grows until requests reach the
endpoint's 150 s limit (see below). The gateway
sheds a request to OCR when the policy picks the VLM but the VLM pool already
has *limit* requests outstanding. Each run had 120 measured requests after 10
warm-ups; latency is measured from each request's *scheduled* send time, so
coordinated omission cannot hide the queue.

### Selection on the validation workload

| VLM limit | Shed | VLM share | Served EM (120 cards) | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| none | 0 | 76.7% | **97.74%** | 89.0 s | 151.2 s | 151.5 s |
| 4 | 36 | 60.8% | 95.95% | 14.9 s | 21.0 s | 21.7 s |
| 2 | 44 | 54.2% | 95.36% | 5.8 s | 10.5 s | 11.0 s |
| 1 | 66 | 35.8% | 93.57% | 1.2 s | 6.1 s | 6.2 s |

**Rule:** lowest p95 whose served EM is at most one point below no-shedding
(floor 96.74%); ties to the larger limit. **No limit qualifies, so the rule
selects no shedding** ([`e4_selection.json`](../../results/serving/e4_selection.json),
[`select_shedding.py`](../../experiments/select_shedding.py)).

Shedding works as a latency control: a limit of 1 cuts p95 from 151 s to 6 s
under the same overload. But on validation every shed request goes to a reader
that is 9 points worse, so even the gentlest limit costs 1.8 points. The
accuracy lost is roughly *shed share × accuracy gap on those cards*: limit 1
sheds 55% of requests and loses 4.2 points. Under contract 13.5's one-point
budget, this workload cannot afford shedding.

### The hidden timeout: "no shedding" was not quite no shedding

The no-shedding p95 and p99 are both ≈ 151 s, and its VLM share (76.7%) is
below the policy's 90.8% on the same cards. Both are caused by a timeout nobody
configured. A Modal web endpoint answers any request still running after
**150 s** with an HTTP 303 redirect to a result URL
([Modal: request timeouts](https://modal.com/docs/guide/webhook-timeouts)).
The gateway's own upstream timeout was 300 s, so the platform's limit fired
first. The gateway's client does not follow redirects, so it saw an error and,
with fallback enabled (the default), answered from OCR:

| Run | Fallbacks after 150 s | First at | Served VLM share | Intended VLM share |
|---|---:|---:|---:|---:|
| validation, no limit | 17 / 120 | 350 s into the run | 76.7% | 90.8% |
| test, no limit | 31 / 120 | 297 s into the run | 65.8% | 91.7% |
| any run with a limit | 0 | — | — | — |

![E4 timelines on test](../figures/phase7/shedding_timeline.png)

The lower panel shows it directly: the VLM queue grows linearly until latency
reaches the ceiling, after which every VLM-routed request becomes an orange
OCR fallback at 151 s. So the "no shedding" run actually **shed late**. It paid
the full 150 s wait first, and the VLM went on computing each abandoned answer,
using GPU time on work nobody would receive. Its percentiles are capped by the
platform; the real queueing delay would have been longer.

This does not change the decision. Scoring the frozen policy as intended (every
VLM-routed card answered by the VLM) on the same cards raises the no-shedding
baseline and makes every limit look *worse*
([`e4_selection.json`](../../results/serving/e4_selection.json), `sensitivity`):

| Split | Always OCR | Intended policy, no limit | Served, no limit (with fallbacks) | Limit 4 | Limit 2 | Limit 1 |
|---|---:|---:|---:|---:|---:|---:|
| validation | 89.88% | **98.69%** | 97.74% | 95.95% | 95.36% | 93.57% |
| test | 95.71% | **97.50%** | 97.14% | — | — | 96.19% |

### Test confirmation

The preregistered confirmation runs no shedding and the chosen limit. The rule
chose no shedding, so that run is the confirmation. Limit 1 was added as an
**exploratory** run (not preregistered), to see the trade-off on test:

| Test run (120 cards) | Shed | Fallbacks | VLM share | Served EM | p50 | p95 | p99 | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no limit | 0 | 31 | 65.8% | 97.14% | 106.6 s | 151.2 s* | 151.4 s* | 0.22/s |
| limit 1 (exploratory) | 68 | 0 | 35.0% | 96.19% | 1.2 s | 6.6 s | 7.3 s | 0.30/s |

\*capped by the 150 s endpoint limit.

On test, OCR is only 2.3 points behind the VLM on these cards (95.71% vs 97.98%; 9.6 points on the validation cards), so shedding is
much cheaper than on validation: limit 1 costs 0.95 points against the served
baseline and 1.31 points against the intended one. **It still misses the
one-point budget against the intended baseline**, and the frozen decision
stands either way: the selection was made on validation, and test is not used
to choose.

**Reading E4.** Under 1.5× overload of the VLM, without load awareness the
system degrades in the worst order. Everyone waits 2.5 minutes, then up to a quarter
of requests are answered by the cheap model anyway, and the GPU wastes time on
abandoned work. A limit of 1 trades the same kind of answers for a 6 s tail. Whether
that trade is acceptable depends on the accuracy gap between the readers on
the incoming traffic. It was 9.6 points on validation and 2.3 on test, which is
why the decision rests on validation and is reported as a negative result for
this workload.

## E5 — balancing work across unequal GPUs

**Setup (preregistered).** The VLM pool gets a second, *different* node:
`vlm_x`, requested as an A10G and placed by the `us` pin in **us-west** (the
device reports itself as `NVIDIA A10`). Always VLM, closed loop with 6 users, 48
measured requests after 4 warm-ups per balancer, same cards in the same order.

| Balancer | p50 | p95 | p99 | Mean | Throughput | $ / 1,000 req. |
|---|---:|---:|---:|---:|---:|---:|
| round robin | 9.2 s | 30.1 s | 30.3 s | 15.3 s | 0.34/s | 2.49 |
| **least outstanding** | 9.3 s | **16.5 s** | **16.6 s** | **11.6 s** | **0.44/s** | **1.89** |

What each node did ([`requests.csv`](../../results/serving/requests.csv), medians):

| Balancer | Node | Requests | Inference | Network | Queue wait | Busy |
|---|---|---:|---:|---:|---:|---:|
| round robin | L4, us-central | 24 | 5.38 s | 104 ms | **22.7 s** | 92% |
| round robin | A10, us-west | 24 | 3.01 s | 152 ms | 0.0 s | **51%** |
| least outstanding | L4, us-central | 18 | 5.39 s | 110 ms | 10.1 s | 90% |
| least outstanding | A10, us-west | 30 | 3.00 s | 152 ms | 5.5 s | 85% |

- **Round robin is blind to speed.** It gives each node half the requests. The
  A10 finishes its half and idles at 51% busy while the L4's queue reaches 23 s.
  The tail is set entirely by the slower node.
- **Least outstanding adapts using only the gateway's counters.** It sent
  62.5% of requests to the A10. The speed-proportional ideal is 64%
  (1/3.0 s ÷ (1/3.0 s + 1/5.4 s)). p95 fell 45%, throughput rose 32%, and both
  nodes stayed busy.
- **The faster GPU was also the cheaper one per answer.** At list price the A10G
  costs 38% more per second than the L4 but finished each card 44% faster, so
  each VLM answer cost about $0.0009 on the A10G versus $0.0012 on the L4.
  The farther placement (us-west, +45 ms network) was irrelevant next to a 2.4 s
  saving in inference.
- **Parity on a different GPU.** The A10 answered 54 cards. 53 were identical to
  the L4 benchmark; one (`alb_id/76/template/jpeg/3`) read the given name
  `Diellza` as `Dielza`. Served accuracy is computed from the L4 benchmark, so the
  least-outstanding row overstates it by one field (98.81% reported, 98.51%
  actual). Changing hardware is not output-neutral, even with identical weights
  and greedy decoding.

## E6 and E7 — not run

Both were preregistered and implemented
([`serving_sweep.py e6`](../../experiments/serving_sweep.py) stops the `vlm_x`
app partway through a closed-loop run; [`cold_start.py`](../../experiments/cold_start.py)
times deploy → first answer). Neither was run.

After E5, the deployment (T4, L4, A10G) stayed up idle for about 8.5 hours.
A background wait loop meant to detect the end of E5 never finished, because
its `pgrep -f` pattern matched its own command line. Idle `min_containers = 1`
GPUs bill like busy ones. That used up the project's $30 Modal credit, and the
remaining experiments would have been paid out of pocket, so the user decided
to stop. The [Modal guide](../guides/modal-usage.md#controlling-cost) records
the lesson: stop apps between experiments and wait on a process by its PID.

What is known without them:

- **Failure handling (E6)** is unit-tested (`fallback_to_cheap`, per-call
  error capture) and was exercised for real in E4, where 48 VLM calls failed at
  the platform's 150 s limit and every one was answered by OCR with status 200.
  What was not measured is a node *disappearing* from a two-node pool: how fast
  least-outstanding stops sending to it, and the error burst while connections
  fail.
- **Cold start (E7).** The [feasibility probe](modal-feasibility.md) measured
  31 s from a cold container to the first OCR/Donut answer on a T4. The VLM cold
  start (8.8 GiB of GPU memory to fill) was not measured.

## Cost of the whole serving phase

| Item | Amount |
|---|---:|
| Modal metered usage, December to date (all apps, including idle hours) | $32.44 |
| covered by the monthly credit | −$30.00 |
| **billed** | **$2.34** |
| E2B (two 4 vCPU nodes) | paid from the one-time E2B credit |

The per-request costs in the tables above use list prices for the measured
windows only, without region multipliers. They describe the system's
efficiency, not the project's bill, which was dominated by idle time.

## Limitations

- **One node per pool** in E3 and E4. Two VLM nodes appear only in E5.
- **Short runs.** 30–120 measured requests per point. A p99 rests on the
  slowest one or two requests, and Little's law shows edge effects at c = 8.
- **Served accuracy is benchmark accuracy** on the served cards (parity
  2,079/2,080 on the benchmark GPU types, 53/54 on the A10). It covers the
  first 60–120 cards of each workload, not the whole split.
- **The VLM's speed varied by host**: 3,984 ms median inference in the
  benchmark, 5,149–5,390 ms on the L4 hosts used here. Capacity numbers are for
  these hosts.
- **The client hop is an artifact of the setup.** E2B's ingress adds ≈ 500 ms per
  1 MB upload even within one data center. A production client would not pay
  it, so the OCR path's served latency is pessimistic.
- **E4's no-shedding baseline is truncated** by the 150 s endpoint limit; its
  tail would be worse without it.
- **E6 and E7 were not run** (above).
- **Region-pinning multipliers** (1.25–1.75×) are excluded from cost per
  request.

## Reproduction

```bash
C="$HOME/.claude/skills/sandbox-providers/scripts/with_creds.py e2b --"   # injects E2B_API_KEY
# GPU workers on Modal (Python 3.13 client), pinned to the US region group
KYC_NODES=ocr_a,vlm_a KYC_REGION=us PYTHONPATH=src:. \
    uv run -p 3.13 --no-project --with modal==1.7.0 modal deploy -m experiments.serving_workers
# CPU nodes on E2B, then one preregistered experiment at a time
$C uv run -q experiments/serving_cluster.py up --workers outputs/serving/workers-main.json
$C uv run -q experiments/serving_cluster.py probe e0-network probe-main
$C python3 experiments/serving_sweep.py e3
$C python3 experiments/serving_sweep.py e4 --session e4-shedding --policy sharpness --rate 0.3203 \
    --workload-dir workload-validation
# stop everything as soon as the runs end
.venv/bin/modal app stop kyc-router-workers
$C uv run -q experiments/serving_cluster.py down
# analysis, CPU only
PYTHONPATH=src:. .venv/bin/python -m experiments.analyze_serving
PYTHONPATH=src:. .venv/bin/python -m experiments.select_shedding
```

E5 additionally deploys `vlm_x` under its own app (`KYC_NODES=vlm_x KYC_APP=kyc-router-vlmx`)
and runs `serving_sweep.py e5 --ocr URL --vlm URL --vlm-x URL`. The full command
list is in the [Modal guide](../guides/modal-usage.md#serving-nodes).
Credentials come from the local wrapper and the ignored `outputs/serving/tokens.json`;
no token appears on a command line.

## Decision

- **Serve the OCR-first cascade.** It is the only routed policy whose tail
  stays bounded as load grows (p99 12.3 s at c = 8 versus 42–44 s for the
  tree, threshold, and Always VLM). It sends 92% of requests away from the
  scarce GPU and costs 9% as much per request as Always VLM.
- **Do not shed by load** on this workload. Every limit cost more than the
  one-point budget on validation. Instead, set the gateway's upstream timeout
  *below* the platform's 150 s, so the gateway, not the platform, decides when
  to give up.
- **Balance a VLM pool by least outstanding requests**, never round robin, as
  soon as its nodes differ. Prefer the faster GPU when it is cheaper per answer,
  as the A10G was here.
- **Keep region pinning** and record placement from inside every worker.

