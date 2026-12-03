# Phase 7 — Distributed serving under load

**Complete: 2026-12-03.** The frozen v2 routers ran as a distributed system: a
load generator and a gateway on E2B CPU sandboxes in Ashburn, an OCR worker on
a Modal T4 and VLM workers on a Modal L4 (and, for E5, an A10G). Every hop
was timed on a single clock, every served answer was checked against the
benchmark, and five experiments (E0, E1, E3, E4, E5), plus the placement smoke
runs, measured what the offline numbers leave out. Report: [distributed serving](../experiments/distributed-serving.md).

## Result in brief

Served answers matched the benchmark in 2,079 of 2,080 comparisons on the
benchmark's GPU types (53 of 54 on the A10), so the differences below are
systems behavior, not model behavior.

- **Network.** The model is not always the slowest part. An OCR request took
  973 ms end to end, of which inference was 345 ms and the upload through E2B's ingress 500 ms. One
  unpinned GPU placed in Asia had cost 510 ms per hop.
- **Load.** Each pool saturates at its own ceiling (OCR ≈ 2.6/s, one L4 ≈
  0.19/s). A routed policy's capacity is the VLM's capacity divided by the
  share of requests it sends there. At 8 users the cascade kept **p99 at 12.3 s**,
  against 43.2 s for Always VLM, with 10.9× the throughput and 9% of the cost per
  request.
- **Shedding (E4).** Shedding under overload cut p95 from 151 s to 6 s but cost
  more than the one-point accuracy budget, so the preregistered rule chose no
  shedding. The no-shedding run also revealed a hidden 150 s platform timeout
  that silently turned late VLM requests into OCR answers.
- **Balancing (E5).** Least-outstanding balancing across an L4 and an A10G cut
  p95 by 45% versus round robin.
- **Not run.** Node-failure (E6) and cold-start (E7) experiments were dropped
  after idle GPUs used up the Modal credit.

## Deliverables against the roadmap

| [Roadmap](../../PROJECT.md#phase-7--introduce-system-load-and-latency-constraints) item | Delivered | Evidence |
|---|---|---|
| 1. One inference endpoint | `POST /extract` on the gateway; `/infer`, `/echo`, `/stats` on workers | [`gateway.py`](../../src/kyc_router/serving/gateway.py), [`worker.py`](../../src/kyc_router/serving/worker.py) |
| 2. Concurrent traffic | custom async generator, closed loop and open-loop Poisson, scheduled-time latency | [`loadgen.py`](../../experiments/loadgen.py) |
| 3. p50/p95/p99 with queue, inference, end-to-end separated | per request: ingress, gateway decode/features, network per hop, worker decode, queue wait, inference | [`requests.csv`](../../results/serving/requests.csv), [report E3](../experiments/distributed-serving.md#e3--policies-under-closed-loop-load) |
| 4. Throughput | successful requests per second per run | [`runs.csv`](../../results/serving/runs.csv) |
| 5. Increase concurrency until saturation | c = 1, 2, 4, 8 for five policies; every pool saturated | [E3](../experiments/distributed-serving.md#e3--policies-under-closed-loop-load) |
| 6. Observe queueing | worker-side queue wait and per-pool utilization | same |
| 7. Load information in routing, compared with the load-unaware router | outstanding-request shedding (E4), validated then confirmed on test | [E4](../experiments/distributed-serving.md#e4--load-aware-shedding-under-overload) |
| Contract v2: distributed nodes | four roles on separate machines, two providers, placement measured | [E0](../experiments/distributed-serving.md#e0--network-what-each-hop-costs) |
| Done when: accuracy vs VLM usage, vs throughput, vs p99; p99 vs concurrency; routing distribution vs concurrency | all five graphs | [`concurrency_sweep.png`](../figures/phase7/concurrency_sweep.png), [`served_tradeoffs.png`](../figures/phase7/served_tradeoffs.png) |

Extra experiments beyond the roadmap: wire encodings (E1) and balancing
across unequal GPUs (E5). Node failure (E6) and cold starts (E7) were
preregistered but not run.

## Decisions made in this phase

- **Distributed on purpose, simple on purpose** (contract v2): plain HTTPS
  between small FastAPI apps; no broker, mesh, or orchestrator.
- **Fixed pool sizes** (`min_containers = max_containers = 1`), so provider
  autoscaling cannot hide a queue.
- **Region pinning.** An unpinned worker landed in Asia and cost 510 ms per
  hop; workers are pinned. No L4 was free in `us-east`, so the VLM was pinned to
  the `us` group and ran in `us-central` (a recorded deviation).
- **PNG level 1 stays the wire format.** E1 found cheap compression and none
  within 50 ms of each other.
- **No shedding.** The preregistered E4 rule rejected every limit on
  validation: each one cost more than one point of served accuracy.
- **The cascade is the policy to serve.** It is the only routed policy whose
  tail stays bounded as load grows.
- **Least-outstanding balancing** for any pool whose nodes differ (E5).
- **Own timeouts below the platform's.** The gateway's 300 s timeout never
  fired because Modal's 150 s limit always came first; the gateway should be the
  one to decide when to fall back.

## Reusable source added

| Module | Public boundary | Tests |
|---|---|---|
| [`serving/wire.py`](../../src/kyc_router/serving/wire.py) | lossless `encode`, `decode`, `timed_decode` (raw, zlib, PNG, WebP) | [`test_serving.py`](../../tests/test_serving.py) |
| [`serving/worker.py`](../../src/kyc_router/serving/worker.py) | `WorkerCore` (FIFO slot, queue-wait/service timing) and `create_worker_app(core, token=…)`: `/infer`, `/stats`, `/echo` | same |
| [`serving/gateway.py`](../../src/kyc_router/serving/gateway.py) | `Pool`, `Gateway`, `create_gateway_app(settings)`: features, policy, balancers, shedding, cascade, fallback; `/extract`, `/stats`, `/echo`, `/probe`, `/configure` | same |

Node launchers ([`serving_workers.py`](../../experiments/serving_workers.py),
[`serving_cluster.py`](../../experiments/serving_cluster.py),
[`serving_sweep.py`](../../experiments/serving_sweep.py),
[`cold_start.py`](../../experiments/cold_start.py)) are research scripts, not
package code. How to run them: [Modal guide](../guides/modal-usage.md).

## Learning material

| Document | Concepts |
|---|---|
| [Distributed serving](../learning/distributed-serving.md) | nodes and failure domains, network cost, HTTPS stages, ingress proxies and placement, one clock per measurement, queues and utilization, routed capacity, Little's law and its edge effect, percentiles, closed vs open loop, coordinated omission, balancing, shedding, fallback, cold starts |
| [Notebook 08](../../notebooks/08_serving_and_final.ipynb) | request anatomy, probes, the concurrency sweep, Little's law, parity, E4–E7 tables |

## Limitations

- One node per pool except in E5; 30–120 measured requests per point.
- Served accuracy is benchmark accuracy on the first 60–120 cards of each
  workload, not the full split.
- The E2B ingress inflates every request by ≈ 500 ms; a production client
  would not pay it.
- The VLM ran 29–35% slower on the serving L4 hosts than in the benchmark, so
  capacity numbers belong to those hosts.
- E4's no-shedding percentiles are capped by the 150 s endpoint limit.
- E6 (node failure) and E7 (cold start) were preregistered and implemented but
  not run. About 8.5 hours of idle GPU time, caused by a broken wait loop,
  used up the Modal credit; $2.34 was billed and further GPU work was stopped by
  the user's decision. Full account and cost: [report](../experiments/distributed-serving.md#e6-and-e7--not-run).

## Handoff to Phase 8

Phase 8 joins the served columns (`results/serving/runs.csv`) with the one-time
test evaluation to make the final comparison, and explains the result with
post-test regime, ablation, and failure analyses.
