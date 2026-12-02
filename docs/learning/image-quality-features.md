# Image-quality features: what a router is allowed to see

A router must decide which extractor to run *before* it knows the answer. In v1
it may only look at five cheap numbers computed from the canonical image
([contract 11.2](../../EXPERIMENT_DESIGN.md#112-router-observable-image-features)).
This note explains each one, why it can carry information about extraction
difficulty, and how it can mislead. The implementation is
[`quality.py`](../../src/kyc_router/quality.py), the frozen values are in
[`quality_features_v1.json`](../../configs/quality_features_v1.json), and the
executed walk-through is [notebook 06](../../notebooks/06_benchmark_analysis.ipynb).

## Observable versus privileged information

**What it is.** A feature is *observable* if a deployed system can compute it
from the request alone. *Privileged* information exists only offline: the
degradation family and severity we applied, the ground-truth fields, and whether
each pipeline was right.

**Why it matters here.** The benchmark stores both kinds side by side, so it is
easy to train a "router" on `severity` and get an impressive number. Such a
router cannot exist in deployment, because real requests do not arrive labelled
"JPEG, level 4". The contract therefore forbids those inputs
([section 11.3](../../EXPERIMENT_DESIGN.md#113-forbidden-router-inputs)). The
[usage guide](../guides/benchmark-usage.md#columns-of-benchmarkcsv) marks which
columns are which.

**What can go wrong.** Leakage can be indirect. A feature tuned to reproduce the
severity label, or a threshold chosen from pipeline outcomes, quietly carries
privileged information into the router. That is why the dark/bright cut-offs
were calibrated without labels or outcomes
([calibration report](../experiments/quality-feature-calibration.md)).

## From color to one gray value

Every feature starts by converting the RGB card to one brightness channel with
OpenCV's ITU-R BT.601 weights:

```text
gray = 0.299 R + 0.587 G + 0.114 B      (rounded to uint8, 0 = black, 255 = white)
```

Green dominates because human vision is most sensitive to it. The conversion
throws away color: a red stamp and a gray stamp of equal luminance look the same.
That is acceptable here because all seven fields are printed in dark ink on a
light card. See [OpenCV's color conversion documentation](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html).

## Sharpness: variance of the Laplacian

**What it is.** The Laplacian is a second derivative of the image. OpenCV's
default 3 × 3 version computes, at every pixel,

```text
L(x, y) = I(x-1, y) + I(x+1, y) + I(x, y-1) + I(x, y+1) - 4 I(x, y)
```

On a flat region it is zero. Across a crisp black-on-white letter stroke it
swings strongly positive and negative. The **variance** of `L` over the whole image
summarizes how much edge energy exists. The measure is popular for autofocus and
blur detection; see Pech-Pacheco et al., *Diatom autofocusing in brightfield
microscopy: a comparative study* (ICPR 2000), and OpenCV's
[Laplace operator tutorial](https://docs.opencv.org/4.x/d5/db5/tutorial_laplace_operator.html).

**Why it appears here.** Gaussian blur spreads each edge over several pixels, so
the second derivative shrinks. Downsampling then re-enlarging does the same.
Both families should lower sharpness, and recognition models also depend on stroke
edges.

**How it can mislead.**

- *It measures content, not only focus.* A card with more text has more edges. The
  same blur gives different absolute values on different cards.
- *Artifacts are edges too.* Strong JPEG compression removes fine detail but adds
  8 × 8 block boundaries and ringing, which are new edges. In the benchmark, JPEG
  lowered median validation sharpness only from 2,936 to about 1,006 (level 4) and it
  **rose** again at level 5 (1,110). Blur took it to 3.
- *It is not independent of exposure.* The Laplacian is linear, so multiplying the
  image by a factor `k` multiplies `L` by `k` and its variance by `k²`. Underexposure
  by 0.15 should give about 0.15² × 2,936 ≈ 66. The benchmark measured 68. A dark but
  perfectly focused card looks "blurry" to this feature.
- *Scale matters.* Values depend on resolution. They are comparable here only
  because every observation is the same 1084 × 680 canonical size.
- *Real photos live elsewhere.* Rectified photos had median sharpness about 190–250,
  similar to a level-2 *blurred* template. Thresholds learned on synthetic templates
  may not mean the same thing on photos.

The [benchmark report](../experiments/degradation-benchmark.md#what-the-router-can-see)
shows every family's measured response.

## Mean brightness and contrast

**Mean brightness** is the average gray value. **Contrast** here is the standard
deviation of gray values: how spread out dark and light are. A clean card has a
light background (median gray about 197) with dark text, so it has a high mean
and a large spread.

Multiplying by an exposure factor scales both, until clipping. Underexposure
compresses everything toward 0: the mean and the spread both fall. Overexposure
pushes the background to 255, where it stops (*clips*). The mean rises but then
saturates, and the spread may *rise* first as the background brightens away from
the ink, then fall as more pixels pile up at 255.

**How it can mislead.** A genuinely dark card design or a dark background left in
a photograph lowers the mean without any exposure problem. A global mean says
nothing about *where* the damage is. A shadow across one field can ruin it
while barely moving the mean.

## Dark and bright pixel fractions: histogram tails

**What it is.** The share of pixels at or beyond an extreme gray level:

```text
dark_pixel_fraction   = share of pixels with gray <= 33
bright_pixel_fraction = share of pixels with gray >= 229
```

They describe the *tails* of the histogram, where information is lost. Once many
pixels sit at 255, differences between "white card" and "light-gray letter" are
gone, and no model can recover them.

**Why the cut-offs are percentiles.** "Very dark" only means something relative to
normal images. Here, 33 and 229 are the 1st and 99th percentiles of real clean
training photos, so an ordinary capture has about 1% of pixels in each tail. The
[calibration report](../experiments/quality-feature-calibration.md) shows why
absolute values such as 8 or 250 would mostly measure printed ink instead.

**Concrete example.** On validation templates, the median bright fraction is
0.045 when clean, 0.274 at overexposure level 1, and 0.927 at level 5. The dark
fraction is 0.036 when clean and barely moves (0.075) until underexposure level 5,
where the whole background drops below 33 (0.935). Mean brightness falls steadily
instead. Neither feature alone describes underexposure well, and together they do.

**How it can mislead.** Ink is dark by design, so even a perfect card has about
3–4% "very dark" pixels. A card with a larger portrait or bolder text has a higher
baseline. Real highlights are local: 4% saturated pixels can sit exactly on the
document number or harmlessly on the portrait.

## Cost: features must be cheaper than the decision they inform

A router only helps if computing its inputs costs much less than the work it can
save. These five features need one color conversion, one 3 × 3 filter, and a few
reductions over about 737,000 pixels. The benchmark recorded their CPU time for
every observation (`feature_latency_ms`): a median of **3.4 ms**, about 1.2% of an
OCR request (291 ms) and 0.7% of a Donut request (494 ms). See the
[latency section](../experiments/degradation-benchmark.md#latency).

## What these features cannot see

The benchmark found that most of the oracle's validation gain comes from
**content**: specific identities whose surname or number one pipeline misreads on
almost every variant, including the clean card. OCR reads `agani` as `againi` on all
26 template views of one card, and Donut reads it correctly on 23. No global image statistic distinguishes those two strings.
Image-quality features can at best capture the *damage-driven* part of the routing
opportunity. That is a property of the feature set, not a bug in the router, and it
bounds what Phase 6 can achieve
([analysis](../experiments/degradation-benchmark.md#most-of-the-opportunity-is-content-not-image-quality)).

## Where to see it executed

- Implementation and tests: [`quality.py`](../../src/kyc_router/quality.py),
  [`test_quality.py`](../../tests/test_quality.py).
- Calibration evidence: [quality-feature calibration](../experiments/quality-feature-calibration.md).
- Feature response per family and severity:
  [figure](../figures/phase5/quality_features.png) and
  [notebook 06](../../notebooks/06_benchmark_analysis.ipynb).
- Whether these features actually predict which pipeline wins is **Phase 6's**
  question, not Phase 5's.
