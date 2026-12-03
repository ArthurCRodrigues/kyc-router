# Final evaluation: regimes, ablations, and failures (Phase 8)

**Script:** [`experiments/final_analysis.py`](../../experiments/final_analysis.py)
(deterministic, CPU only, needs the local MIDV images for the gallery).
**Inputs:** the tracked development table [`benchmark_v2.csv`](../../results/benchmark_v2.csv),
the one-time test table [`results/test/benchmark_test.csv`](../../results/test/benchmark_test.csv),
the frozen [`router_policies_v1.json`](../../configs/router_policies_v1.json), and,
when present, the served runs in [`results/serving/`](../../results/serving/).
**Outputs:** [`results/final/`](../../results/final/), [`docs/figures/phase8/`](../figures/phase8/).
**Status of this evidence:** everything here is **post-test analysis**. It
explains the frozen result; it does not replace it. Ablation routers are fit
and selected without test data, by the frozen rule, and reported on test only
for comparison.

## Questions

The roadmap's Phase 8 asks:

1. Does routing help on clean images, and does it help more under moderate
   degradation?
2. At which severity does each pipeline fail?
3. What happens without blur (sharpness) information?
4. Phase 6 blamed in-sample labels for the weak v2 trees. Is that the whole
   story?
5. What do the failures look like?

Served-latency questions (p99 under load, cost) are answered in
[distributed serving](distributed-serving.md).

## 1. Regimes: where routing pays

Macro Field EM per regime, pair v2. "Cascade VLM" is the share of requests the
cascade escalates. Each regime has 15 identities; clean and photo have 105
field samples each, mild and moderate 1,050, severe 525.

| Split | Regime | Always OCR | Always VLM | Cascade (VLM share) | Oracle | Oracle − VLM |
|---|---|---:|---:|---:|---:|---:|
| validation | clean | 93.33 | **100.00** | 93.33 (0%) | 100.00 | 0.00 |
| validation | mild 1–2 | 92.57 | **100.00** | 93.33 (3%) | 100.00 | 0.00 |
| validation | moderate 3–4 | 90.00 | **99.81** | 92.95 (13%) | 99.81 | 0.00 |
| validation | severe 5 | 88.38 | **98.86** | 90.48 (8%) | 99.24 | +0.38 |
| validation | photo | 91.43 | **99.05** | 94.29 (13%) | 99.05 | 0.00 |
| test | clean | **97.14** | 96.19 | **97.14** (0%) | 100.00 | +3.81 |
| test | mild 1–2 | 97.33 | 97.62 | **98.19** (7%) | 99.52 | +1.90 |
| test | moderate 3–4 | 96.10 | **97.90** | 97.52 (9%) | 99.62 | +1.71 |
| test | severe 5 | 91.62 | **97.33** | 92.95 (8%) | 99.05 | +1.71 |
| test | photo | 91.43 | **94.29** | 93.33 (27%) | 95.24 | +0.95 |

![Accuracy per regime](../figures/phase8/regimes.png)

- **On clean test cards the VLM is the weaker reader** (96.19% vs 97.14%):
  its Cyrillic surname error (below) is present before any degradation. Routing
  everything to the expensive model is not automatically safe.
- **The cascade beats both fixed pipelines on mild test degradation**
  (98.19%). It gains the most over OCR where OCR's output becomes
  *invalid*. It gains little at severity 5, because severe blur makes OCR
  produce valid-looking wrong text, which the cascade cannot detect.
- **Routing has more value on test than on validation.** On validation the
  VLM is essentially an oracle by itself. On test, the per-card choice is worth
  1.7–3.8 points in every regime, but no deployable signal captures it.

## 2. When does each pipeline break?

First severity at which a pipeline loses more than 5 points against its own
clean accuracy, per family ([`failure_onset.csv`](../../results/final/failure_onset.csv)):

| Family | OCR val / test | Donut val / test | VLM val / test |
|---|---|---|---|
| blur | 4 / 5 | 3 / 3 | never / never |
| downsampling | never / 5 | 5 / 5 | never / never |
| JPEG | 3 / never | 1 / 5 | never / never |
| overexposure | 3 / 3 | 5 / 5 | never / never |
| underexposure | never / never | 4 / 5 | never / never |

The VLM never loses five points within the tested ladders; its worst
severity-5 cell is 96.2% (test, downsampling). OCR breaks first under
overexposure (severity 3) and blur (4–5). **No severity in the frozen ladders
makes both readers fail**, so the "both fail" cases below come from identity
content and real photos, not from synthetic damage.

## 3. Ablation: no blur information

The v2 tree procedure was rerun with sharpness removed (four features), fit on
train labels, and selected on validation by the frozen rule
([`ablations.csv`](../../results/final/ablations.csv)).

| Router | Selected | Validation EM | VLM share | Test EM | VLM share | Meets the rule on validation |
|---|---|---:|---:|---:|---:|:---:|
| frozen tree (five features) | depth 2, leaf 10, balanced | 94.81% | 32.6% | 96.75% | 30.1% | ✗ |
| tree without sharpness | depth 1, leaf 10, balanced: `mean_brightness ≤ 180.5 → OCR` | 98.20% | 75.1% | 97.00% | 74.6% | ✗ |
| *cascade (reference)* | — | 92.70% | 8.1% | 96.75% | 8.4% | ✗ |
| *Always VLM (reference)* | — | 99.68% | 100% | 97.50% | 100% | ✓ |

Without sharpness, the tree cannot isolate the few blurry cards and falls back
to a coarse brightness split that sends three quarters of all cards to the VLM.
It is more accurate than the frozen tree only because it calls the VLM more
often. Sharpness lets a router be cheap; it does not make it accurate.

## 4. Ablation: honest labels

OCR was fine-tuned on the training identities, so training labels understate
how often the VLM helps (17.8% of training rows versus 49.6% of validation
rows). Validation identities were never seen by OCR, so their labels are
honest. This ablation fits trees on **validation** labels, chooses
hyperparameters by identity-grouped 5-fold cross-validation inside validation
(same rule), and reports on test.

| Router | Selected | Validation EM (5-fold CV) | VLM share | Test EM | VLM share |
|---|---|---:|---:|---:|---:|
| tree on honest labels | depth 1, leaf 10, balanced: `dark_pixel_fraction ≤ 0.039 → VLM` | 97.50% | 66.9% | 96.44% | 70.6% |

**Honest labels did not rescue the feature router.** It calls the VLM on 71%
of test cards and is *less* accurate than the cascade, which calls it on 8%.
The label bias was real, but it was not the main problem. On the cards where
OCR and the VLM disagree, the five image-quality features carry almost no
signal about *who* is right. The disagreements are about content (a name the
VLM rewrites, a digit OCR swaps), as Phase 5 found for OCR and Donut.

## 5. Failure gallery

One representative case per failure type, chosen by the rule printed above
each panel ([cases](../../results/final/failure_gallery_cases.csv)). Fields that
both readers got right are omitted.

![Failure gallery](../figures/phase8/failure_gallery.png)

1. **OCR fails, VLM succeeds** (validation, blur 5): OCR inserts a letter in
   the surname (`Corbajaram`), drops one from the given name (`Atrit`), and
   reads the expiry date with dots (`14.09.2029`), which the normalizer does
   not accept. The VLM reads all seven fields.
2. **The VLM writes Cyrillic into a Latin name** (test, clean template):
   `Gacafери` for `Gacaferi`. It looks right to a human and fails exact
   match. It is the VLM's single largest error source on test (25 fields),
   and it is the only non-Latin output in all 2,700 VLM replies. **A script
   validator ("Latin letters only") would catch every instance.** The frozen
   validators do not check script, so this is a recommendation, not a
   measured fix.
3. **The cascade keeps a valid-looking wrong OCR answer** (test, JPEG 5):
   OCR reads the document number `863988363` as `353988363`, nine digits and
   semantically valid, so the cascade never asks the VLM, which was right.
4. **Both fail** (test, real photo with glare): the glare band crosses the
   birth date; OCR guesses a valid date and the VLM produces an impossible one
   (`36-01-1995`). Neither is right.
5. **OCR beats the VLM on a real photo** (test): glare covers the expiry
   date, which both readers miss, and the VLM also drops a letter from
   `Blerta` (`Blera`).

## Limitations

- Post-test analysis on 15 test identities. Differences of a point or two
  between ablations are within identity-level noise.
- The honest-label tree is fit on only 405 rows from 15 identities, so its
  cross-validation estimate is noisy.
- Regime and onset tables reuse the frozen synthetic ladders. Real-world
  degradations combine families, which was not tested.

## Reproduction

```bash
PYTHONPATH=src:. .venv/bin/python -m experiments.final_analysis
```

Rerun after `experiments.analyze_serving` to include the served columns in
`main_comparison.csv`.
