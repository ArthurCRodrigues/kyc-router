# Quality-feature threshold calibration

**Executed 2026-11-27, run `20261127T113104959306Z`.** This froze the two
remaining calibration values in the contract: the cut-offs behind
`dark_pixel_fraction` and `bright_pixel_fraction`. The rule was declared before
the run and before any Phase 5 pipeline outcome existed. No test pixel was
opened.

| Value | Frozen | Meaning |
|---|---:|---|
| `dark_threshold` | **33** | a pixel is *very dark* if its gray value is ≤ 33 |
| `bright_threshold` | **229** | a pixel is *nearly saturated* if its gray value is ≥ 229 |

Authoritative values: [`configs/quality_features_v1.json`](../../configs/quality_features_v1.json).
Concepts: [image-quality features](../learning/image-quality-features.md).

## Question

The contract ([section 11.2](../../EXPERIMENT_DESIGN.md#112-router-observable-image-features))
lists five router-observable features. Two of them need a gray-level cut-off, and
the contract requires it to be frozen from training/validation data only
([section 20](../../EXPERIMENT_DESIGN.md#20-remaining-calibration-work)). What
should "very dark" and "nearly saturated" mean for this workload?

## Why not just pick 0 and 255, or look at outcomes?

- **Absolute extremes are dominated by content.** Before choosing a rule we looked
  at clean training templates. **2.7%** of their pixels are ≤ 8 and **3.6%** are
  ≤ 32. A mask showed these are the printed text, the portrait's hair, and the
  signature: dark *by design*, not because of exposure. On the templates' own
  distribution the 1st percentile is gray **1**. A template-anchored "very dark"
  would just count ink.
- **Outcome-tuned thresholds would leak the routing label into a feature.**
  Choosing a cut-off because it best separates OCR wins from Donut wins makes
  feature calibration part of router fitting. Phase 6 would then select a router
  on a feature that was already shaped by the same labels. Degradation labels
  were also not used to select, so the features are not tuned to recognize our
  own synthetic ladder.

## Rule

Reference distribution: grayscale values (`cv2.COLOR_RGB2GRAY`) of the **clean,
ground-truth-rectified photographs of the 70 training identities**. These are
real captures across all eight MIDV conditions, the closest thing available to
"ordinary acquisition variation": 51,598,400 pixels.

```text
dark_threshold   = floor(1st percentile)   = floor(33.0)  = 33
bright_threshold = ceil(99th percentile)   = ceil(229.0)  = 229
```

So by construction about 1% of an ordinary training photo's pixels are "very
dark" and about 1% are "nearly saturated". A higher fraction signals an image
outside ordinary variation in that direction.

## Checks

### Stability across splits

| Pixel pool | Pixels | 1st percentile | 99th percentile |
|---|---:|---:|---:|
| Training photos (reference) | 51,598,400 | **33** | **229** |
| Validation photos | 11,056,800 | 30 | 216 |
| Training templates | 51,598,400 | 1 | 235 |
| Validation templates | 11,056,800 | 1 | 235 |

The low percentile is stable (33 → 30). The high percentile is **13 gray levels
lower** in validation. That is not noise in the rule. It reflects which capture
conditions each split happens to contain: no validation identity falls in the
`outdoors` or `highlights/reflections` groups, which produce the brightest photos.
This is a limitation to remember. Percentile thresholds are only as
representative as the reference pool, and 15 validation identities cover only six
of the eight conditions.

### Response to exposure (validation templates, median per level)

| Level | Under: mean gray | Under: dark fraction | Over: mean gray | Over: bright fraction |
|---:|---:|---:|---:|---:|
| 0 (clean) | 185.7 | 0.036 | 185.7 | 0.045 |
| 1 | 157.3 | 0.038 | 201.9 | 0.274 |
| 2 | 129.5 | 0.040 | 220.5 | 0.670 |
| 3 | 92.6 | 0.050 | 233.5 | 0.856 |
| 4 | 55.3 | 0.075 | 239.6 | 0.906 |
| 5 | 27.4 | **0.935** | 242.3 | 0.927 |

`bright_pixel_fraction` responds from the mildest overexposure. Underexposure
needs a very different reading: the dark fraction barely moves until level 5,
when the whole card background (median gray 197) is multiplied by 0.15 and falls
below 33. Mean brightness tracks underexposure gradually. **The two features are
complementary, not redundant**: mean brightness says "darker overall", the dark
fraction says "pixels crushed to near-black".

### Response to real conditions (median per photo)

| Training condition | Mean gray | Dark fraction | Bright fraction |
|---|---:|---:|---:|
| highlights/reflections | 166.5 | 0.0010 | **0.0438** |
| low light | **119.7** | 0.0161 | 0.0000 |
| text background | 128.7 | **0.0233** | 0.0002 |
| outdoors | 171.5 | 0.0129 | 0.0057 |
| table background | 174.0 | 0.0061 | 0.0032 |
| keyboard background | 153.7 | 0.0046 | 0.0003 |
| cloth background | 177.0 | 0.0018 | 0.0004 |
| projective distortion | 179.2 | 0.0005 | 0.0016 |

The bright fraction picks out real highlight/reflection captures (about 4.4% vs
≤ 0.6% elsewhere) without having been tuned on them. Low-light photos are the
darkest on average. `text background` has the highest median dark fraction; we
did not investigate why, so no cause is claimed. These
comparisons are **descriptive**: each identity has one photo, so condition and
identity are confounded ([contract 10.7](../../EXPERIMENT_DESIGN.md#107-real-capture-evaluation)).

## Reproduction and artifacts

```bash
PYTHONPATH=src .venv/bin/python -m experiments.calibrate_quality_features
```

Script: [`calibrate_quality_features.py`](../../experiments/calibrate_quality_features.py).
Saved locally in `outputs/phase5_calibration/20261127T113104959306Z/`:
`proposal.json` (rule, percentiles, source hashes), `calibration_features.csv`
(every computed feature), `exposure_ladder_medians.csv`,
`photo_condition_medians.csv`, and `environment.json`. The script only proposes;
values were copied into the config by hand, so rerunning it cannot silently change
the frozen thresholds. [`verify_phase5`](../../experiments/verify_phase5.py)
checks that the config still equals this proposal.

Environment: Python 3.14.10, OpenCV 5.0.0, NumPy 2.5.3, i5-12400; deterministic CPU work.

## Decision and limitations

Freeze 33/229 as `quality_v1`. Do not revisit them from Phase 5 or 6 outcomes. A
change would be a new feature version with its own report.

- The rule anchors on 70 photos from two phones and one layout. A different
  capture population would need a new reference pool.
- Validation's 99th percentile differs by 13 levels because of condition
  coverage. The threshold is a fixed definition, not a claim about every split.
- Dark fraction includes ink on every card (about 3–4% on clean templates), so
  its baseline depends on how much text and dark portrait a card has.
- These features describe the image. They do not establish that it is hard for
  either pipeline. That is measured in the [benchmark](degradation-benchmark.md).
