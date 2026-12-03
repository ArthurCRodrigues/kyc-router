# Distributed serving: nodes, networks, queues, and tails

Contract v2 turns the router into a small distributed system: a gateway node
decides, worker nodes on remote GPUs compute, and a load generator on yet
another machine plays the users. This note explains the ideas needed to build
and *measure* such a system honestly. Rules: [contract 22.6](../../EXPERIMENT_DESIGN.md#226-serving-contract).
Code: [`serving/`](../../src/kyc_router/serving/). Evidence:
[serving and load report](../experiments/distributed-serving.md).

## Why split one program into nodes

**What it is.** A *node* is a separate process on (usually) a separate machine,
reachable only over the network. Our system has four roles:

```text
load generator  --HTTP-->  gateway  --HTTP-->  OCR worker(s)   (cheap GPU)
 (CPU node)               (CPU node)  \-->     VLM worker(s)   (large GPU)
```

**Why it appears here.** The two pipelines need very different hardware: a
small GPU reads crops well, while the VLM needs a 24 GB data-centre GPU. Putting
each model on the hardware it needs, and scaling each pool independently, is the
everyday reason real systems are distributed. It also gives separate *failure
domains*: losing the VLM node should degrade answers, not stop the service.

**What can go wrong.** Every hop adds serialization, network transfer, and a
new way to fail. A distributed design is only better if those costs are smaller
than what it buys, and you can only know that by measuring them.

## The network is not free

**What it is.** Moving a request costs *latency*, roughly round-trip time
(RTT) plus connection setup, plus *bytes divided by bandwidth*, plus the CPU time
to encode and decode the payload.

**How the project uses it.** A canonical card is 1084 × 680 × 3 = 2.2 MB of raw
pixels. The project only allows **lossless** encodings
([`wire.py`](../../src/kyc_router/serving/wire.py)), because one changed pixel can
change a generated character and break parity with the benchmark. The encodings
trade bytes for CPU:

| Encoding | Bytes (clean card) | Idea |
|---|---:|---|
| raw | 2.21 MB | no work, most bytes |
| zlib | 1.87 MB | generic compression |
| PNG | ≈1.57 MB | image-aware filters + deflate |
| WebP lossless | 1.20 MB | best compression, most CPU |

The gateway forwards the *original bytes* to the worker instead of re-encoding,
so the image is compressed once and decoded once per node that needs pixels.
Connections are reused (HTTP keep-alive) so TLS and TCP setup are paid once per
connection, not per request.

**What can go wrong.** Compression that saves 40% of bytes is a loss if the link
is fast and the CPU is slow. The right choice depends on the measured link,
which is why the [serving report](../experiments/distributed-serving.md) measures
it instead of assuming it.

## Anatomy of one HTTPS request

**What it is.** A request to `https://…` goes through stages, and `curl -w` can
time each one from the client:

| Stage | curl variable | What happens |
|---|---|---|
| DNS | `time_namelookup` | turn the host name into an IP address |
| TCP | `time_connect` | three-way handshake: one round trip to the *first* machine that answers |
| TLS | `time_appconnect` | key exchange and certificates: about one more round trip |
| first byte | `time_starttransfer` | request sent, server-side work done, first response byte back |

**Why it matters here.** These stages tell you *which machine* is slow. From the
gateway node, TCP to Modal's endpoint took **0.2 ms** and TLS about 10 ms, yet
the first byte of a trivial `/stats` reply took about **260 ms**. TCP ends at
the first machine that answers, Modal's edge proxy in the same AWS region. The
260 ms is everything *behind* that proxy. A ping-style RTT would have suggested
the network was nearly free.

**What can go wrong.** A fresh connection pays DNS + TCP + TLS once. A
keep-alive connection pays it once per connection, not per request. Mixing the
two in one average hides the difference. The project's probes keep the first
request of each connection separate.

## Ingress proxies and placement: the hops you did not draw

**What it is.** Cloud platforms rarely let traffic reach your process directly.
An HTTPS *ingress* (edge proxy) terminates TLS, checks access tokens, and
forwards the request to wherever your container actually runs. On a
serverless GPU platform that container may sit in a **different region** from the
edge you connected to.

**How the project found it.** The first OCR node was deployed without a
region. Modal's URL said `us-east`, but the worker's own label reported
`ap-southeast`: the GPU had been placed in Asia. Every request therefore
crossed the Pacific twice. Gateway→worker network time was about 510 ms per
request. Pinning the function to `us-east` (`KYC_REGION`) brought it to about
75 ms. The model, code, and outputs were identical; only placement changed.
Region pinning has a price multiplier, recorded in
[`serving_prices_v1.json`](../../configs/serving_prices_v1.json). See the
[serving report](../experiments/distributed-serving.md) for the runs.

With the containers pinned, the same `curl` breakdown separates the hops
cleanly. TCP still ends after 0.2 ms at an Ashburn edge for every endpoint, but
the wait for the first byte differs:

| From the gateway (Ashburn) to | Container region | Wait after TLS (median) |
|---|---|---:|
| OCR worker | us-east | 34 ms |
| VLM worker | us-central | 55 ms |
| *(unpinned smoke run, OCR)* | *ap-southeast* | *≈ 490 ms round trip* |

The extra ≈ 20 ms for the VLM is one Virginia–Iowa round trip. It appeared
because no L4 was free in us-east, so the pin had to be widened to the `us`
region group.

The client side has its own proxy: E2B's ingress, which holds the access token
for the gateway node. It added about 130 ms to an empty request even though the
load generator and the gateway run in the same Ashburn data center. Uploads
through it ran at only a few MB/s.

**What can go wrong.** Region names in URLs describe where the *front door* is,
not where the work happens. Record placement from inside the worker (Modal sets
`MODAL_REGION`), and decompose latency per hop. Otherwise placement shows up as
"the model is slow".

## One clock per measurement

**What it is.** Each machine has its own clock, and clocks on different
machines disagree by milliseconds or more (*clock skew*). Subtracting a
timestamp taken on machine A from one taken on machine B mixes that error into
the result.

**How the project uses it.** Every duration is a difference of two timestamps
from **the same** clock (`time.perf_counter()` on one machine):

- the load generator measures end-to-end latency;
- the gateway measures decode, features, and each upstream call;
- the worker measures decode, queue wait, and service.

The network cost of a hop is then *the gateway's upstream duration minus the
worker's handler duration*. Both are durations, so no skew enters.

## Queues: why waiting dominates under load

**What it is.** A GPU serves one batch-size-one request at a time. When requests
arrive faster than it serves them, they wait. Two facts govern this:

- **Utilization** ρ = arrival rate × mean service time. As ρ approaches 1, the
  average wait grows without bound, not linearly.
- **Little's law**: average number in the system = arrival rate × average time
  in the system. If 4 requests are always in flight and each takes 2 s
  end-to-end, throughput is 2 requests/s, whatever the hardware.

**How the project uses it.** The worker ([`worker.py`](../../src/kyc_router/serving/worker.py))
puts every request through an explicit FIFO slot and reports `queue_wait_ms`
separately from `service_ms`. Without that, waiting would be invisible inside
"inference time".

**The capacity of a routed system.** With one OCR node (capacity μ_OCR) and one
VLM node (μ_VLM), a policy that sends a fraction *s* of requests to the VLM can
sustain at most

```text
throughput ≤ min( μ_VLM / s , μ_OCR / (share of requests that use OCR) )
```

In E3, μ_VLM ≈ 0.19/s. The tree (s = 0.33) therefore saturates near
0.19 / 0.33 ≈ 0.57/s; the measured value was 0.54/s. The cascade
(s ≈ 0.07, and every request uses OCR first) peaks near 2/s, where both nodes
are busy. The expensive share is a *capacity* decision, not only a cost one.

**Little's law in a short run.** Throughput × mean latency should equal the
number of closed-loop users c. In a run of only 60 requests it falls below c at
high c, because the measured window starts while warm-up requests are still
finishing and ends while users drain. The project saw 1.00 × c at c = 1 and
0.76–0.91 × c at c = 8. A gap that grows with c / requests is this edge effect;
a gap at c = 1 would mean the measurements disagree.

**What can go wrong.** Provider autoscaling can hide queueing by quietly adding
GPUs. During experiments every pool has a fixed size
(`min_containers = max_containers`), so the queue is visible and the numbers
describe a known amount of capacity.

## Percentiles and tail latency

**What it is.** p50 is the median; p99 is the latency that 99% of requests beat.
Under load the *tail* grows much faster than the median, because a few
requests land behind a long queue or a slow route.

**Why it matters here.** Routing mixes a fast path (OCR) with a slow one (VLM).
Even if only 20% of cards go to the VLM, those requests *are* the tail, and a
busy VLM queue makes the tail longer for everyone routed there.

**What can go wrong.** A p99 from 200 requests rests on the slowest 2. Reports
give the request count next to every percentile and do not over-read small
differences.

## Closed-loop and open-loop load, and coordinated omission

**What it is.**

- **Closed loop:** N virtual users, each sending its next request only after
  the previous reply. Load adapts to the system, so an overloaded system shows
  up as lower throughput.
- **Open loop:** requests arrive on a schedule (for example Poisson at λ/s)
  whether or not earlier ones finished. This is how independent users behave.

**Coordinated omission** happens when a load generator measures from the moment
it *actually* sent a request, after it was itself delayed by the slow system.
The slowest periods then get the fewest samples, and the tail looks better than
users experience it. The project's
[`loadgen.py`](../../experiments/loadgen.py) measures open-loop latency from each
request's **scheduled** send time.

## Load balancing inside a pool

**What it is.** With several identical workers, the gateway must pick one:

- **Round robin:** take turns. Simple, but blind to a node that is temporarily
  slow.
- **Least outstanding requests:** pick the node with the fewest in-flight
  requests. It adapts to slow nodes using only the gateway's own counters, at no
  extra network cost.
- **Power of two choices** (background): sample two nodes and take the less
  loaded. It is almost as good as checking all nodes and scales to large pools.

The project implements the first two ([`gateway.py`](../../src/kyc_router/serving/gateway.py)).

**What E5 showed.** With one L4 (5.4 s per card) and one A10G (3.0 s per card)
in the VLM pool, round robin gave each half the work. The A10G idled half the
time while the L4's queue reached 23 s, and the tail followed the slow node.
Least outstanding sent 62.5% of requests to the A10G, close to the
speed-proportional 64%, and cut p95 from 30 s to 17 s. It needed no knowledge
of GPU types: a faster node simply has fewer requests outstanding.

**Price per hour is not price per answer.** The A10G costs 38% more per second
than the L4 but finished each card 44% faster, so each answer was cheaper on
it. Compare hardware by cost per request at the measured service time.

## Load-aware routing and load shedding

**What it is.** A quality router decides from the image alone. A *load-aware*
router also looks at system state. Here, if the policy picks the VLM but the VLM
pool already has `expensive_max_outstanding` requests in flight, the request is
**shed** to OCR: a slightly less accurate answer now instead of a better answer
much later.

**What can go wrong.** Shedding trades accuracy for latency. The serving report
therefore records both the accuracy of the answers actually returned and the
latency, so neither side of the trade is hidden.

## Timeouts, fallback, and retries

A request to a dead or stuck node must not wait forever. The gateway sets a
timeout per upstream call. If the expensive path fails, it **falls back** to the
cheap path and records the event. Blind retries are avoided: retrying into an
overloaded node adds load exactly when the node can least absorb it (a *retry
storm*).

**Every hop has a timeout, including the ones you did not set.** In E4 the
gateway's own upstream timeout was 300 s, but Modal's web endpoints stop waiting
after **150 s** and answer with an HTTP 303 redirect to a result URL. The
gateway does not follow redirects, so under overload every VLM request that
queued past 150 s became an OCR fallback. The "no shedding" run therefore shed
anyway, only late: users waited the full 150 s first. Two further costs
followed:

- **Wasted work.** The VLM container kept computing each abandoned request,
  because nothing cancels a function call when its HTTP client gives up. Busy
  GPU time went into answers nobody received.
- **Capped percentiles.** p95 and p99 were 151 s because the platform ended the
  wait, not because the queue was that short.

The lesson: list the timeout of every proxy on the path (ingress, edge,
load balancer, worker), keep your own timeouts *shorter* than the platform's so
that your code decides what happens, and treat a latency plateau at a round
number as a timeout until proven otherwise. Evidence:
[serving report, E4](../experiments/distributed-serving.md#the-hidden-timeout-no-shedding-was-not-quite-no-shedding).

## Cold starts

A serverless GPU container must start, load weights (gigabytes), and warm up
before its first request; the [Modal feasibility probe](../experiments/modal-feasibility.md)
measured 31 s for the OCR/Donut container.
Experiments therefore keep nodes warm. The planned cold-start measurement
for the serving nodes (E7) was not run, so the VLM's cold start is unknown. A
system that scales to zero pays a cold start in the tail of its first request
after idling. The opposite choice, keeping containers warm, bills every idle
second: in this project idle GPUs cost more than all measured traffic
([cost record](../experiments/distributed-serving.md#cost-of-the-whole-serving-phase)).

## Where to see it executed

- Wire formats: [`wire.py`](../../src/kyc_router/serving/wire.py), [`test_serving.py`](../../tests/test_serving.py).
- Worker queue and timing: [`worker.py`](../../src/kyc_router/serving/worker.py).
- Gateway, balancing, shedding, fallback: [`gateway.py`](../../src/kyc_router/serving/gateway.py).
- Pinned Modal nodes: [`serving_workers.py`](../../experiments/serving_workers.py).
- Traffic and percentiles: [`loadgen.py`](../../experiments/loadgen.py).
- Measured results: [serving and load report](../experiments/distributed-serving.md).
- Background reading: Little, "A proof for the queuing formula L = λW" (1961);
  Dean and Barroso, ["The tail at scale"](https://research.google/pubs/the-tail-at-scale/) (2013);
  Mitzenmacher, "The power of two choices in randomized load balancing" (2001);
  Gil Tene on coordinated omission, ["How NOT to measure latency"](https://www.youtube.com/watch?v=lJ8ydIuPFeU).
