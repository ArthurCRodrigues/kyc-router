# Trustworthy benchmark evidence: sealing, leakage, and uncertainty

Phase 5 produces thousands of rows, which makes it easy to forget how much
independent evidence there is and which rows can honestly answer which question.
This note explains four safeguards the [benchmark](../experiments/degradation-benchmark.md)
uses. The authoritative rules are in the
[experimental contract](../../EXPERIMENT_DESIGN.md#5-evaluation-unit-and-split).

## Rows are not independent evidence

**What it is.** The benchmark has 2,295 development observations and 32,130
field scores. But only **85 identities** were sampled. Each identity contributes
one clean template, 25 synthetic variants of that same template, and one photo.
The 27 rows share a name, a document number, a portrait, and a printed layout.

**Why it matters here.** The benchmark has a real example. OCR reads validation
identity `alb_id/00`'s surname `agani` as `againi` on the clean template and on
all 25 degraded variants. That is one weakness seen 26 times, not 26 independent
weaknesses. Treating 405 validation observations as 405 independent coin flips
would make intervals far too narrow.

**How the project handles it.** Results are always reported with raw numerators
and denominators, and the number of identities behind them. Headline intervals
use an **identity (cluster) bootstrap**. Each replicate draws 15 validation
identities *with replacement* (some twice, some not at all), keeps all 27 rows
of each drawn identity, and recomputes the statistic. The 2.5th and 97.5th
percentiles of 2,000 replicates form a 95% interval. Resampling whole identities
keeps the within-identity correlation inside every replicate.

**What can go wrong.** A bootstrap over 15 clusters is coarse: the interval is
only as trustworthy as the assumption that these 15 identities resemble future
ones. It cannot repair a systematic issue, such as constant nationality text or
one layout. Treat the interval as "how much would this number move with other
identities like these", not as a guarantee.

**Where to see it.** [`identity_bootstrap`](../../src/kyc_router/oracle.py) and its
[test](../../tests/test_oracle.py); intervals in
[`results/analysis/strategies.csv`](../../results/analysis/strategies.csv).
For background, see Efron and Tibshirani, *An Introduction to the Bootstrap*
(1993), and the cluster-bootstrap discussion in
[Field and Welsh (2007)](https://doi.org/10.1111/j.1467-9868.2007.00593.x).

## In-sample optimism: the training rows know the answers

**What it is.** A model evaluated on data it was trained on usually looks better
than it will on new data. The difference is *in-sample optimism*.

**Why it appears here.** Both frozen extractors were fine-tuned on the **clean
templates and photos of the 70 training identities**. Their benchmark rows
are therefore partly memorized. Synthetic variants are new pixels, but the names
and numbers behind them were seen in training. A decoder can recall a seen
surname from a blurry hint, and an unseen surname offers no such hint.

**What the benchmark measured.** Donut got **490/490** fields right on clean
training templates but 99/105 on clean validation templates. Across controlled
training rows, Donut was strictly better on 315 observations and OCR on only 52.
On validation the split was **109 vs 109**. On training rows Donut looks like the
stronger pipeline. On unseen identities OCR is stronger (90.81% vs 88.64%). In-sample
optimism did not just inflate a number. It reversed a conclusion.

**How the project uses it.** Every table reports training and validation
separately, and the validation rows are the honest estimate. The training-
validation gap is itself a result: it shows how much a router trained on training
rows will see an easier world than it will face. Phase 6 must fit on training
rows but **select** on validation rows for exactly this reason.

**What can go wrong.** Pooling train and validation into one accuracy number
would silently mix memorized and unseen identities. Concluding "Donut is robust to
blur" from training curves alone would overstate robustness.

**Where to see it.** Dotted (training) versus solid (validation) curves in the
[accuracy figure](../figures/phase5/accuracy_vs_severity.png) and the gap table
in the [report](../experiments/degradation-benchmark.md#training-is-in-sample).

## A sealed holdout and a hash commitment

**What it is.** A *holdout* set is kept away from every design decision so it can
measure the final system once. It only works if nobody, consciously or not, adapts
a decision to it. Looking at its results counts as adapting. A *hash commitment*
proves later that a file has not changed: publishing the SHA-256 of a file fixes
its exact bytes, because finding a different file with the same hash is
infeasible.

**Why it appears here.** The roadmap asked Phase 5 to run both pipelines on test,
but the contract says routers must be frozen *before* test is evaluated
([section 15](../../EXPERIMENT_DESIGN.md#15-experimental-procedure)). If test
complementarity were plotted now, every Phase 6 choice (which feature, which
threshold, how deep a tree) could drift toward what works on those 15 identities.

**How the project uses it.** Test inference ran in the same session and process as
everything else, so its outputs are directly comparable. But the runner never
read test reference strings, nothing scored the outputs, and their SHA-256 is
committed in [`results/sealed_test_commitment.json`](../../results/sealed_test_commitment.json).
When Phase 6 has frozen its routers, the unsealing step checks the hash, reads
references for the first time, and scores once.

**What can go wrong.** A hash proves the *records* are unchanged. It cannot prove
nobody peeked. Discipline still matters, which is why the runner prints no
accuracy and the builder refuses test references with a `PermissionError`.
Rerunning test inference later would also break comparability with the committed
file. It would be a new experiment, not a quiet replacement.

**Where to see it.** [`run_benchmark.py`](../../experiments/run_benchmark.py)
(writes `sealed_test/`), [`benchmark_data.py`](../../experiments/benchmark_data.py)
(`read_truth` guard), [`verify_phase5.py`](../../experiments/verify_phase5.py)
(re-hashes it), and the [usage guide](../guides/benchmark-usage.md#the-sealed-test-split).
The general idea is discussed in
[Dwork et al., "The reusable holdout" (Science, 2015)](https://doi.org/10.1126/science.aaa9375).

## Record outcomes once, analyze many times

**What it is.** The benchmark separates *measurement* (running models, about 35
minutes of GPU time) from *analysis* (scoring and summarizing, about 2 CPU
minutes). Raw predictions, token IDs, and latencies are stored per request.

**Why it matters.** A router experiment evaluates many route choices over the same
rows. If each evaluation reran the models, latency noise and accidental changes
would leak into comparisons. With stored outcomes, any route choice is evaluated
by *selecting* already-measured results. That is how the oracle and every Phase 6
router will be scored.

**What can go wrong.** Stored latency is one warm request per observation under
one session's conditions. It supports comparisons of mean cost between routes, not
claims about tail latency under concurrent load. That is Phase 7's job. Also, a
route-selection estimate ignores the router's own cost. The feature time is
recorded separately so it can be added back.

**Where to see it.** [`build_benchmark.py`](../../experiments/build_benchmark.py)
and [`summarize_strategy`](../../src/kyc_router/oracle.py).
