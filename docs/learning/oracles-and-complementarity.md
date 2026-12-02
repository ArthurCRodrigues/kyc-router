# Complementarity, routing labels, and the oracle

Phase 5 asks whether routing between OCR and Donut is worth studying at all. A
router can only help where the pipelines **disagree** in a useful way. This note
explains how the project measures that disagreement and what the "oracle" upper
bound does and does not mean. Rules: [contract sections 11 and 13](../../EXPERIMENT_DESIGN.md#11-defining-and-estimating-difficulty).
Results: [benchmark report](../experiments/degradation-benchmark.md).
Executed walk-through: [notebook 06](../../notebooks/06_benchmark_analysis.ipynb).

## Difficulty is relative to a pipeline

**What it is.** An image is not simply "hard". A blurred card may be hard for a
crop-by-crop OCR that sees each blurry field alone, but easier for a model that
reads the whole card and can use context. Equally, a model that learned the
layout may hallucinate a plausible but wrong name. The contract therefore defines
difficulty by *outcome*: which pipeline got which fields right
([11.1](../../EXPERIMENT_DESIGN.md#111-difficulty-is-outcome-relative)).

**Why it matters.** Average accuracy hides this. On clean validation cards the two
pipelines tie (194 vs 193 of 210 fields), but they could still fail on different
cards. Only paired, per-observation outcomes reveal that.

## The outcome matrix

**What it is.** For every observation, record whether each pipeline succeeded, and
count the four combinations:

```text
                    Donut correct     Donut wrong
OCR correct         both_correct      ocr_only
OCR wrong           donut_only        both_wrong
```

Only the two off-diagonal cells contain routing opportunity. `both_correct` needs
no help, and in `both_wrong` neither route saves the observation.

**Two levels of "correct".** The project reports the matrix at two levels:

- **Field level:** one cell per observation × field. This shows *which fields*
  change hands. For example, Donut may fix surnames OCR misreads while losing dates
  under blur.
- **Document level:** "correct" means all seven fields exact (Document EM). This is
  strict: six of seven counts as wrong.

**What can go wrong.** A large `both_wrong` cell at document level can hide a lot
of partial complementarity. Two pipelines each getting six of seven fields, on
different fields, are both "wrong" at document level, yet a field-level view shows
they disagree. That is why the routing label below uses counts, not Document EM.

## The routing label and the tie rule

**What it is.** The contract's label for each observation
([13.3](../../EXPERIMENT_DESIGN.md#133-offline-routing-label)):

```text
DONUT if Donut has more correct required fields than OCR
OCR   otherwise
```

Ties go to OCR, including `7 = 7` and `0 = 0`. The objective is to use the expensive
path only when it actually helps, and OCR is the cheaper path. The benchmark
verifies this ([latency](../experiments/degradation-benchmark.md#latency)).

**How the project uses it.** `oracle_route` in [`oracle.py`](../../src/kyc_router/oracle.py)
implements the rule, and `preference` keeps the three-way
`ocr_better / tie / donut_better` distinction for analysis. Phase 6 will fit routers
to predict this label from image features.

**What can go wrong.** The label hides *margin*. "Donut better by one field" and
"Donut better by seven" are both just `DONUT`. A router that misses the first costs
little; one that misses the second loses a whole document. That is why routers are
judged by the fields they actually return, not by label accuracy
([13.6](../../EXPERIMENT_DESIGN.md#136-router-evaluation-metrics)).

## The oracle

**What it is.** A hypothetical router that always picks the label, as if it had the
answer key. Its accuracy is the best any two-route selector could achieve on these
observations, under the tie-to-OCR rule. Its Donut usage is the smallest Donut
share that achieves that accuracy.

**Why it appears here.** It decides whether routing research is worth doing
([13.4](../../EXPERIMENT_DESIGN.md#134-oracle)):

- If the oracle barely beats the stronger fixed pipeline, even a perfect router
  gains little. A negative result is a valid finding.
- If the oracle beats it clearly while using Donut on only a minority of
  observations, there is headroom. Whether cheap image features can *find* that
  minority is Phase 6's question.

**How the project uses it.** [`summarize_strategy`](../../src/kyc_router/oracle.py)
scores any route choice by selecting already-measured outputs. "Always OCR",
"Always Donut", and "Oracle" are three choices passed to the same function. That
yields Macro Field EM, per-field EM, CER, Document EM, Donut usage, mean
latency, zero-correct rate, and agreement with the oracle.

**What can go wrong.**

- **It is not deployable.** The oracle uses correctness. Quoting its number as a
  router result would be a serious error.
- **It is not the absolute ceiling.** It picks one pipeline per *document*. A
  per-*field* selector could do better, but it is a different system with a
  different cost structure. Notebook 06's exercise computes it for contrast.
- **It overfits noise.** On a few observations, one pipeline wins by luck, such as
  one borderline character. The oracle captures those wins too, though no
  feature-based router could predict them. Expect real routers to recover only part
  of the oracle's gain.
- **Its latency is optimistic.** It adds no feature or router cost, and a cascade
  that runs OCR first and then Donut would pay for both.

## What the benchmark found

On the 390 controlled template observations of the 15 validation identities:

| Strategy | Correct fields / 2,730 | Macro Field EM | Donut usage |
|---|---:|---:|---:|
| Always OCR | 2,479 | 90.81% | 0% |
| Always Donut | 2,420 | 88.64% | 100% |
| Oracle | 2,615 | 95.79% | 27.9% |

Read it as a learner would:

1. **Neither dominates.** OCR is better on 109 observations, Donut on 109, and they
   tie on 172. Routing is worth studying.
2. **The headroom is about 5 points** (identity-bootstrap 95% interval 2.1–8.2). It
   needs Donut on fewer than three in ten observations.
3. **The opportunity has two sources.** 83 of the 137 fields the oracle gains are
   cases where Donut was *already* the only correct reader of that identity's field
   on the clean card. They are about content (a name OCR misreads), not damage.
   The rest appear under degradation: OCR wins 12/15 at the strongest overexposure,
   and Donut wins 8/15 at JPEG level 3. An image-quality router can only hope for
   the second kind.
4. **The training split looks different.** On memorized training identities Donut
   is better 315 times and OCR only 52. A label distribution can depend on which
   identities the models saw.

Full evidence: [benchmark report](../experiments/degradation-benchmark.md#complementarity).

## Dominance: when routing cannot help

If one pipeline is at least as accurate on every observation *and* cheaper, the
oracle is simply "always that pipeline", and routing is pointless. The benchmark
checks this per family and severity: where does each pipeline win, and does the
pattern change with damage? A pipeline can dominate on clean cards and lose under
blur. That is exactly the kind of structure a quality-feature router might
exploit.

A subtler version applies here. On validation, OCR is both **more accurate** and
**cheaper** on average. The contract's objective (stay within one point of the
stronger fixed pipeline while minimizing Donut use) is then met by Always OCR at 0%
Donut. The oracle shows that routing could still *raise* accuracy above Always OCR.
How to present that tradeoff is a decision Phase 6 must make before the test split
is opened ([report](../experiments/degradation-benchmark.md#a-consequence-for-the-v1-routing-objective)).

## Where to see it executed

- Implementation and tests: [`oracle.py`](../../src/kyc_router/oracle.py),
  [`test_oracle.py`](../../tests/test_oracle.py).
- Tables: [`outcome_matrix.csv`](../../results/analysis/outcome_matrix.csv),
  [`strategies.csv`](../../results/analysis/strategies.csv),
  [`severity_curves.csv`](../../results/analysis/severity_curves.csv).
- Figures: [success matrix](../figures/phase5/success_matrix.png),
  [where each pipeline wins](../figures/phase5/complementarity_by_severity.png).
- Background reading on selecting among models per input:
  [Rice, "The algorithm selection problem" (1976)](https://doi.org/10.1016/S0065-2458%2808%2960520-3),
  which introduced the idea of choosing a solver from cheap problem features, and
  the "virtual best solver" (oracle) used to bound such selectors.
