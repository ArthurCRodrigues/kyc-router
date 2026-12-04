# Adaptive KYC Pipeline — Project Overview & Roadmap

## Current project status

As of 2026-12-03:

- **Phase 0 — Define the Experiment: complete.** The authoritative v1
  decisions are recorded in [`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md).
- **Phase 1 — Explore MIDV-2020: complete for the initial experiment.** The
  executable investigation and its outputs are in
  [`notebooks/01_explore_midv.ipynb`](notebooks/01_explore_midv.ipynb).
- **Phase 2 — Image Processing and Rectification: complete.** See the
  [Phase 2 delivery record](docs/phases/phase-2.md) for the outputs, checks, and
  known capture limitations.
- **Phase 3 — Build the OCR Pipeline: complete.** The user authorized closure
  and source extraction. The [delivery record](docs/phases/phase-3.md) records
  adoption of the fine-tuned checkpoint, validation evidence, regressions,
  frozen policy, and notebook-to-source verification. The reusable OCR path
  is in [`src/kyc_router/`](src/kyc_router/); start with the
  [usage guide](docs/guides/ocr-usage.md) and
  [architecture](docs/architecture.md).
  [Pretrained](docs/experiments/ocr-baseline.md),
  [fine-tuning](docs/experiments/ocr-finetuning.md), and
  [resource-profiling](docs/experiments/ocr-resource-profile.md) reports retain
  historical evidence. Profiling variants are not adopted defaults. Test data
  remain sealed. Engineering completion does not
  assert that the learner has completed every understanding check.
- **Phase 4 — Build the OCR-Free Pipeline: complete.** The
  [delivery record](docs/phases/phase-4.md) inventories all executed A–D notebooks,
  learning material, actual resource/training/comparison evidence, reusable
  Donut/serialization source, tests, packaging, and artifact verification.
  [Epoch 10](docs/experiments/donut-finetuning.md) is frozen as `donut_v1`:
  **193/210 validation fields (91.90%)**, versus OCR's **194/210 (92.38%)**.
  Donut has lower CER and higher measured latency; name/number errors and the
  frozen-encoder/Adafactor resource compromise remain explicit. Start with
  [usage](docs/guides/donut-usage.md) and the
  [comparison report](docs/experiments/ocr-donut-comparison.md).
  Learner reflections are not marked as passed merely because notebooks executed.
- **Phase 5 — Build the Benchmark Dataset: complete (2026-11-27).** The
  [delivery record](docs/phases/phase-5.md) maps every task to evidence. Both
  frozen paths ran on 2,700 clean, degraded, and photographed observations;
  train/validation outcomes are in [`results/benchmark.csv`](results/benchmark.csv).
  On validation templates, Always OCR **90.81%**, Always Donut **88.64%**, and the
  non-deployable oracle **95.79%** at **27.9%** Donut usage (+4.98 points, 95% CI
  2.09–8.17). Most of that gain is content-driven, and training rows are in-sample.
  See the [benchmark report](docs/experiments/degradation-benchmark.md). Quality
  thresholds were [frozen](docs/experiments/quality-feature-calibration.md) before
  any outcome. Test inference ran sealed, committed by SHA-256, and was opened
  only after Phase 6 froze its routers.
- **Phase 5b — A stronger expensive path (contract v2): complete (2026-12-03).**
  The [delivery record](docs/phases/phase-5b.md) covers selection and the
  benchmark. A zero-shot VLM, `vlm_v1` (Qwen3-VL-4B), reads **99.68%** of
  validation fields against OCR's 90.83%, and **97.50% vs 95.59%** on the sealed
  test split. It costs about 4 s per card on an L4. Reports:
  [selection](docs/experiments/vlm-selection.md), [benchmark](docs/experiments/vlm-benchmark.md).
- **Phase 6 — Build the Router: complete (2026-12-03).** The
  [delivery record](docs/phases/phase-6.md) covers both pairs: policies were fit on
  train, selected on validation, frozen by hash, then evaluated once on test.
  The OCR-first cascade is the best deployable policy for both pairs on test:
  v1 96.47% (beats both pipelines); v2 96.75% at 8.4% VLM usage, within one
  point of Always VLM. It failed that target on validation, and in-sample labels
  biased the trees. See the [routing report](docs/experiments/routing.md).
- **Phase 7 — Distributed Serving: complete (2026-12-03).** The
  [delivery record](docs/phases/phase-7.md) covers a gateway and load generator
  on E2B and OCR/VLM workers on Modal GPUs, timed hop by hop. Served answers
  matched the benchmark in 2,079 of 2,080 comparisons. At 8 users the cascade's
  p99 was 12.3 s against 43.2 s for Always VLM, at 10.9× the throughput.
  Load shedding was rejected by its preregistered rule. A hidden 150 s platform
  timeout and least-outstanding balancing (−45% p95) are recorded. The
  node-failure and cold-start experiments were not run, because idle GPUs used
  up the Modal credit. Report: [distributed serving](docs/experiments/distributed-serving.md).
- **Phase 8 — Final Experiments and Write-Up: complete (2026-12-03).** The
  [delivery record](docs/phases/phase-8.md) states the final result: the
  cascade retained 99.2% of the VLM's test accuracy with 91.6% fewer VLM calls.
  It failed the target on validation, and the VLM is weaker on clean test
  cards. Post-test regimes, ablations, and a failure gallery are in the
  [final evaluation](docs/experiments/final-evaluation.md).
- **After the roadmap: class demo (2026-12-03).** A two-minute, offline page in
  [`demo/`](demo/index.html) replays recorded requests from the served system.
  It adds no new evidence or decision; see the [demo guide](docs/guides/class-demo.md).

This file remains the broad roadmap. When an older provisional statement here
differs from the frozen v1 experiment, `EXPERIMENT_DESIGN.md` is authoritative.

## 1. Project Summary

This project studies a simple **identity-document processing pipeline** with **adaptive model routing**.

The system will receive an image of an identity document and return structured fields such as:

```json
{
  "document_number": "...",
  "surname": "...",
  "given_names": "...",
  "date_of_birth": "...",
  "expiry_date": "...",
  "nationality": "...",
  "sex": "..."
}
```

The interesting part is not only extracting the fields. We want to compare two different inference paths:

1. a **modular OCR-based pipeline**, and
2. an **OCR-free document model**, initially Donut.

Later, we will build a small decision model that learns when each path should be used.

The final experiments will study how this routing decision changes under:

- image degradation;
- model confidence;
- throughput;
- concurrent requests;
- p50 / p95 / p99 latency;
- limited compute resources.

The project is intentionally designed for **consumer hardware** such as a gaming PC or MacBook. It is a learning and research project, not a production KYC platform.

---

# 2. Main Research Question

A useful working research question is:

> Can an identity-document processing system selectively route documents between a lightweight OCR pipeline and a more expensive OCR-free model in order to preserve field-extraction accuracy while reducing expensive inference and maintaining reasonable latency under load?

We are **not** assuming that Donut will be more accurate or more robust than OCR.

Discovering when each approach succeeds or fails is part of the experiment.

---

# 3. Scope

## Included

The project focuses on **identity-document processing**:

- locating the document in an image;
- rectifying its perspective;
- extracting important identity fields;
- validating extracted values;
- evaluating robustness to degraded images;
- choosing between inference pipelines;
- measuring inference latency and throughput.

## Not included initially

To keep the project realistic, the first version will **not** attempt:

- face matching;
- liveness detection;
- biometric verification;
- NFC reading;
- hologram verification;
- forgery detection;
- AML checks;
- sanctions screening;
- Kubernetes;
- distributed training;
- large-scale production infrastructure.

These can be considered future work, but they are not required for the main research question.

> **Changed by contract v2 (2026-12-02).** Distributed *inference* moved into
> scope: the router became a gateway node that sends each card to OCR or VLM
> worker nodes on cloud GPUs, measured under load. Distributed training and
> production infrastructure remain out of scope. See
> [`EXPERIMENT_DESIGN.md` §22](EXPERIMENT_DESIGN.md#22-contract-version-2-2026-12-02).

---

# 4. Core System Idea

A simplified final architecture may look like this:

```text
                    Identity-document image
                              |
                              v
                    Image-quality features
                              |
                              v
                           Router
                         /        \
                        /          \
                       v            v
              OCR pipeline      OCR-free model
                       \            /
                        \          /
                         v        v
                       Normalized fields
                              |
                              v
                     Semantic validation
                              |
                              v
                            JSON
```

Later, system load may also become an input to the router:

```text
image features ----\
model confidence ---+--> router --> OCR / Donut
queue depth --------/
```

The router should not be told the true synthetic degradation label during real inference.

For example, the benchmark may know that an image is `blur severity 3`, but the real router must work with measurable signals such as:

- blur score;
- brightness;
- contrast;
- fraction of very dark pixels;
- fraction of nearly saturated bright pixels;
- OCR confidence;
- validation failures;
- later, queue depth or system utilization.

---

# 5. Dataset

## Primary dataset: MIDV-2020

MIDV-2020 will be the main dataset.

It provides identity-document images and annotations useful for:

- document localization;
- text fields;
- field values;
- document geometry;
- scans and photographs;
- multiple capture conditions.

For the beginning of the project, we should work with:

- templates;
- still photographs;
- optionally upright/rotated scans.

We should **ignore videos initially**.

They add complexity that does not help answer the first research questions.

## Initial document scope

The first working prototype uses **`alb_id`**, a planar Albanian identity-card
layout from MIDV-2020. Phase 1 confirmed that it has 100 identities, complete
annotations for the seven selected fields, no apparent vertical text among
those fields, and a relatively large, straightforward layout.

Once the entire experiment works for one document type, we can expand to additional identity-card types.

This keeps the early project manageable.

---

# 6. Initial Experimental Contract

Phase 0 is complete. The detailed and authoritative v1 contract is
[`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md). The summary below reflects its
main decisions; changes to a frozen decision must be documented in that file.

## Input

A still image containing one identity document.

## Initial rectification

During the first OCR/OCR-free experiments, use MIDV's **ground-truth document corners**.

This isolates recognition from localization.

```text
MIDV photograph
      |
ground-truth corners
      |
perspective rectification
      |
canonical document
     / \
    /   \
 OCR   Donut
```

Later we replace the ground-truth corners with our own localizer and measure the complete end-to-end pipeline.

## Required v1 fields

Both pipelines return exactly these seven required fields:

- document number;
- surname;
- given names;
- date of birth;
- expiry date;
- nationality;
- sex.

The `alb_id` raw-field mapping is:

```text
number       -> document_number
surname      -> surname
name         -> given_names
birth_date   -> date_of_birth
expiry_date  -> expiry_date
nationality  -> nationality
gender       -> sex
```

There are no optional output fields in v1. `photo`, `face`, and `signature` are
retained as non-textual annotations but are not extraction targets.
`id_number`, `issue_date`, `birth_place`, and `authority` are excluded from the
minimal v1 output.

A field that is absent from a document type must be distinguished from a field that exists but was extracted incorrectly.

## Data split

Use this exact identity-level split:

```text
70 identities training
15 identities validation
15 identities test
```

The split seed is `2026`, and the final assignment will be stored in a
version-controlled manifest. The important rule is **split by underlying
document identity**.

All versions derived from one identity must remain in the same split.

For example:

```text
document_042 clean
document_042 blur_1
document_042 blur_2
document_042 low_resolution
```

must never be distributed across training and test sets.

## Controlled degradations

The controlled v1 benchmark uses four degradation families:

1. blur;
2. downsampling / low resolution;
3. JPEG compression;
4. exposure / brightness, with underexposure and overexposure reported
   separately.

Use severity:

```text
0 = original
1 = very mild
2 = mild
3 = medium
4 = strong
5 = severe
```

The exact parameters for each level will be calibrated and frozen in Phase 2
using only training and validation identities. Only one synthetic degradation
is applied at a time.

Perspective distortion is deferred because it mixes recognition robustness
with rectification/localization error. It will later be studied separately by
perturbing document corners.

These degradations are generated programmatically, so their type and severity are known during benchmarking.

## Real capture conditions

Clean templates are the base for controlled synthetic degradations. Rectified
MIDV photographs separately test whether conclusions transfer to real capture
conditions.

Controlled corruptions and real captures should be treated as different experiments.

## Accuracy metrics

Primary:

**Macro Field Exact Match**

A field is correct only when its normalized prediction equals the normalized ground truth.

Normalization may include harmless changes such as:

- trimming whitespace;
- normalizing case;
- standardizing date formats.

Secondary:

**Character Error Rate (CER)**

CER helps distinguish a one-character mistake from a completely wrong prediction.

Also report **Document Exact Match**:

> Percentage of documents for which every required field is correct.

## Performance metrics

Initially record both:

- model inference latency per request;
- end-to-end pipeline latency per request.

Later add:

- p50 latency;
- p95 latency;
- p99 latency;
- throughput;
- queue latency;
- CPU/GPU utilization;
- memory usage.

## Main optimization objective

Avoid inventing a complicated weighted score.

The first routing goal is:

> Remain no more than one absolute percentage point below the stronger fixed
> pipeline's Macro Field Exact Match while minimizing how often Donut is used.

Later we can add latency constraints.

---

# 7. Roadmap

---

## Phase 0 — Define the Experiment

**Status: Complete (2026-09-15).**

The resulting authoritative artifact is
[`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md).

### Goal

Agree on what is being measured before implementation begins.

### Tasks

- [x] Define project scope.
- [x] Choose MIDV-2020.
- [x] Define the canonical output schema.
- [x] Define initial accuracy metrics.
- [x] Decide how train/validation/test separation works.
- [x] Choose initial controlled degradations.
- [x] Define OCR-based vs OCR-free comparison.
- [x] Decide that ground-truth corners will initially isolate recognition from localization.
- [x] Define the main routing objective.

### What we should have in hand

The broad roadmap in this document and the frozen v1 decisions in
[`EXPERIMENT_DESIGN.md`](EXPERIMENT_DESIGN.md).

We should also have a clear statement such as:

> Both pipelines receive the same rectified document image and produce the same normalized identity-field schema.

### Expected result

We know exactly what a successful experiment looks like.

No model needs to exist yet.

### Technologies

Almost none.

Useful tools:

- Markdown;
- Git;
- GitHub.

### Done when

We can explain:

- what goes into the system;
- what comes out;
- what models are being compared;
- how success is measured.

---

# Phase 1 — Explore MIDV-2020

**Status: Complete for v1 (2026-09-15).**

The completed investigation is
[`notebooks/01_explore_midv.ipynb`](notebooks/01_explore_midv.ipynb). It loads
and visualizes VIA annotations, measures field coverage and missing-value
states, inspects image and document geometry, decodes capture conditions,
defines the identity key, checks common annotation problems, and compares the
five planar ID-card candidates.

Completed outcomes:

- [x] Confirmed the `templates` and `photo` directory and annotation structure.
- [x] Parsed and visualized VIA rectangles and document quadrilaterals.
- [x] Measured field availability and distinguished absent, missing, empty, and
  non-empty annotation states.
- [x] Inspected image dimensions, modes, formats, and relative document area.
- [x] Documented capture-condition encoding and identity/condition confounding.
- [x] Defined the leakage-safe `document_type/sample_id` identity key.
- [x] Compared the five planar card types and selected `alb_id`.
- [x] Froze the seven required v1 fields.
- [x] Measured common annotation and geometry sanity conditions.

## Goal

Understand the dataset before building abstractions around it.

This phase should be exploratory.

A Jupyter notebook is preferable to immediately creating complicated dataset classes.

## Tasks

### 1. Download a small useful subset

Start with:

- `templates`;
- `photo`.

Optionally later:

- upright scans;
- rotated scans.

Do not download/use videos yet unless convenient.

### 2. Understand directory structure

Explore:

- document types;
- image naming;
- annotation files;
- relationship between templates and captured images.

### 3. Understand annotations

Learn how MIDV represents:

- document quadrilaterals;
- text field bounding boxes;
- field names;
- ground-truth values.

### 4. Visualize annotations

Write notebook code that can:

- display an image;
- draw the document boundary;
- draw field rectangles;
- print the value associated with a field.

### 5. Analyze available fields

Count fields across:

- documents;
- document types.

This lets us choose the canonical project schema based on the dataset rather than intuition.

### 6. Select first document type

Selected: `alb_id`.

### 7. Decide the final v1 field list

Selected from actual annotation frequency and card semantics: document number,
surname, given names, date of birth, expiry date, nationality, and sex.

## What we should have in hand

A notebook such as:

```text
notebooks/01_explore_midv.ipynb
```

that demonstrates:

```python
sample.image
sample.document_corners
sample.fields
```

even if those are not yet wrapped in a clean class.

The notebook includes field-count and coverage tables equivalent to:

| Field | Number of documents | Number of document types |
|---|---:|---:|
| document_number | ... | ... |
| birth_date | ... | ... |
| surname | ... | ... |

## Expected result

MIDV is no longer a mysterious directory of files.

We understand how a sample maps to:

```text
image
annotations
document geometry
field geometry
field values
```

We selected `alb_id` and the seven required v1 fields recorded in the
experimental contract.

## Technologies

- Python;
- Jupyter;
- NumPy;
- Pandas;
- matplotlib;
- Pillow;
- basic OpenCV.

No PyTorch training is required.

## What to learn

Only the basics needed to manipulate:

- files;
- JSON;
- NumPy arrays;
- images;
- coordinates;
- simple plots.

## Done when

Given a MIDV image, we can:

1. load it;
2. load its annotation;
3. draw its document boundary;
4. display its text fields;
5. retrieve ground-truth field values.

---

# Phase 2 — Image Processing and Rectification

**Status: Complete (2026-09-16).** The delivered artifacts and validation are
summarized in the [Phase 2 delivery record](docs/phases/phase-2.md). The frozen
calibration values live in the [versioned configuration](configs/controlled_degradations_v1.json).

## Goal

Learn the computer-vision operations that turn an arbitrary document photograph into a normalized document image.

## Main pipeline

```text
photograph
    |
document corners
    |
perspective transform
    |
rectified document
    |
field crops
```

Initially, document corners come directly from MIDV ground truth.

## Tasks

### 1. Learn essential OpenCV concepts

Work with:

- image loading;
- BGR vs RGB;
- resizing;
- grayscale;
- drawing;
- cropping;
- geometric coordinates.

### 2. Rectify documents

Given four known document corners:

- define destination rectangle;
- compute a homography/perspective transform;
- warp the photograph into a canonical card.

Important functions:

```python
cv2.getPerspectiveTransform(...)
cv2.warpPerspective(...)
```

### 3. Normalize document dimensions

Choose one standard output resolution per template/document type.

For example:

```text
rectified card -> fixed width × height
```

The selected dimensions are recorded in the versioned configuration linked
above and apply to both extraction paths.

### 4. Crop known fields

Once the card is rectified, use template annotations to extract field images such as:

```text
surname crop
date-of-birth crop
document-number crop
```

### 5. Implement controlled degradation functions

Create simple functions:

```python
apply_blur(image, severity)
apply_downsampling(image, severity)
apply_jpeg(image, severity)
apply_exposure(image, severity)
```

Keep these deterministic/reproducible where possible.

Apply controlled degradations independently to clean canonical template images.
Underexposure and overexposure are recorded separately. Perspective distortion
is deferred to a later corner-perturbation experiment because it belongs to the
localization/rectification boundary rather than the initial recognition study.

### 6. Build a very simple localizer baseline later

After the recognition experiment works, try an OpenCV-based document localizer:

```text
grayscale
 -> edges
 -> contours
 -> large quadrilateral
 -> four corners
```

This does not need to be sophisticated.

A learned detector can be future work if the simple baseline is insufficient.

## What we should have in hand

Reusable functions similar to:

```python
rectify_document(image, corners)
crop_field(rectified_image, bbox)
apply_degradation(image, kind, severity)
```

The investigations are in:

```text
notebooks/02_rectification.ipynb
notebooks/03_controlled_degradations.ipynb
```

showing several before/after examples.

## Expected result

We can take a MIDV photograph and produce:

```text
original photograph
        ->
clean rectified card
        ->
individual field crops
```

This becomes the shared input preparation for later model experiments.

## Technologies

Primary:

- OpenCV;
- NumPy;
- Pillow;
- matplotlib.

Optional for augmentation:

- Albumentations.

Avoid complex computer-vision frameworks for now.

## Done when

For the selected document type:

- rectification visually works;
- field crops contain the expected text;
- synthetic degradations can be generated at multiple severities.

---

# Phase 3 — Build the OCR Pipeline

**Status: Complete (2026-10-12).** The
[delivery record](docs/phases/phase-3.md) records the adopted model, frozen
settings, source API, validation parity, and known limitations. The tasks below
describe the original phase scope, not additional implementation to start.

## Goal

Create the first complete system that turns a rectified identity document into structured fields.

This is the **modular** path.

## Simplified architecture

```text
rectified document
       |
known field positions
       |
field crops
       |
OCR recognizer
       |
text normalization
       |
structured fields
       |
semantic validation
```

## Important simplification

Do **not** begin by training OCR.

First test a pretrained OCR/text-recognition model.

Training should happen only if experiments show that it is needed.

## Tasks

### 1. Select a pretrained OCR recognizer

A reasonable first experiment is TrOCR or another simple pretrained recognizer.

We do not need to compare ten OCR libraries.

Pick one, make it work, and establish a baseline.

### 2. Run OCR on individual field crops

Example:

```text
[ image containing "12/04/1999" ]
                  |
                 OCR
                  |
             "12/04/1999"
```

### 3. Normalize predictions

Implement simple functions for:

- whitespace;
- case;
- dates;
- common formatting differences.

### 4. Map predictions to the canonical schema

Return something like:

```python
{
    "surname": "...",
    "given_names": "...",
    "date_of_birth": "...",
    "document_number": "..."
}
```

### 5. Add simple semantic validators

Start with easy deterministic rules:

```text
date parses correctly
expiry > date of birth
document number matches expected format
known nationality code
```

Do not build a complicated rules engine.

### 6. Measure accuracy

Calculate:

- exact-match accuracy per field;
- overall field accuracy;
- CER.

### 7. Measure latency

Record how long OCR inference takes.

At this stage, simple Python timing is enough.

### 8. Fine-tune only if necessary

If pretrained OCR fails systematically, then consider fine-tuning on MIDV/synthetic field crops.

Fine-tuning is an experiment, not a requirement for the first baseline.

## What we should have in hand

An interface similar to:

```python
prediction = ocr_pipeline(rectified_document)
```

returning:

```python
{
    "fields": {...},
    "confidence": {...},
    "latency_ms": ...
}
```

Confidence can be basic initially.

## Expected result

The first end-to-end field-extraction baseline.

We should be able to produce a table such as:

| Field | Exact Match | CER |
|---|---:|---:|
| surname | ... | ... |
| birth_date | ... | ... |
| document_number | ... | ... |

This is our first real model benchmark.

## Technologies

Likely:

- Python;
- PyTorch;
- Hugging Face Transformers;
- TrOCR or a similar pretrained recognizer;
- OpenCV;
- NumPy/Pandas.

Avoid:

- custom CUDA;
- distributed training;
- complicated training infrastructure.

## Done when

For a rectified MIDV document, the OCR pipeline can return structured identity fields and we can measure whether they are correct.

---

# Phase 4 — Build the OCR-Free Pipeline

**Status: Complete (2026-10-15).** See the
[delivery record](docs/phases/phase-4.md) for the fulfilled checklist, verified
source/checkpoint, measured results and limits. The
[workshop plan](docs/workshops/phase-4.md) and executed A–D notebooks retain the
learning sequence; the [usage guide](docs/guides/donut-usage.md) documents the API.
The original scope below remains explanatory, not unfinished work to restart.

## Goal

Build a second pipeline that solves approximately the same field-extraction problem using an end-to-end document model.

Initial candidate: **Donut**.

## Conceptual difference

OCR path:

```text
document
 -> crops
 -> OCR
 -> parsed fields
```

OCR-free path:

```text
document image
 -> Donut
 -> structured sequence
 -> fields
```

"OCR-free" does not mean the model does not read text.

It means there is no separately executed OCR engine in the architecture.

## Tasks

### 1. Understand Donut input/output

Learn how to:

- preprocess an image;
- tokenize target output;
- run inference;
- decode generated text.

### 2. Define a target sequence

For example:

```text
<surname>SMITH</surname>
<given_names>JOHN</given_names>
<birth_date>1999-04-12</birth_date>
```

Keep the schema small.

### 3. Build training examples

Convert MIDV annotations into:

```text
input = rectified document image
target = serialized fields
```

### 4. Start from a pretrained model

Do **not** train Donut from scratch.

Fine-tune a pretrained checkpoint.

### 5. Keep training small

Use:

- one/few document types initially;
- modest image resolution;
- small batches;
- early stopping/checkpoints;
- consumer GPU if available.

If hardware is too limited, reduce scope rather than making training infrastructure complicated.

### 6. Evaluate using exactly the same fields as OCR

Both systems must output the same normalized schema.

### 7. Record inference latency

The OCR-free pipeline must be evaluated not just for accuracy but also cost/latency.

## What we should have in hand

An interface similar to:

```python
prediction = donut_pipeline.extract(rectified_document)
```

that returns the same field schema as the OCR pipeline.

## Expected result

Two comparable inference paths:

```text
same input
  |
  +--> OCR pipeline ----> fields
  |
  +--> Donut -----------> fields
```

We should now know their basic:

- accuracy;
- latency;
- failure behavior.

## Technologies

- PyTorch;
- Hugging Face Transformers;
- Donut;
- Pillow/OpenCV;
- Pandas;
- optionally TensorBoard or simple CSV logging.

We do **not** need:

- distributed training;
- MLflow;
- Kubernetes;
- multi-node GPUs.

A CSV file and a few plots are enough.

## Done when

The OCR-free path is frozen, verified on validation, and ready to process the
same samples as OCR with directly comparable outputs. Test evaluation remains
deferred to the later frozen comparison under `EXPERIMENT_DESIGN.md`.

---

# Phase 5 — Build the Benchmark Dataset

## Goal

Run both pipelines against the same controlled samples and record what happens.

This dataset becomes the foundation for routing.

## Tasks

### 1. Generate evaluation samples

For each test document, evaluate:

```text
clean
blur 1..5
downsampling 1..5
JPEG 1..5
underexposure 1..5
overexposure 1..5
```

Each sample receives only one degradation at a time. Exact parameters are
calibrated on training and validation identities in Phase 2 and frozen before
test evaluation.

### 2. Run both pipelines

Every sample must be evaluated by both pipelines offline.

### 3. Record input-quality features

Examples:

- blur score;
- mean brightness;
- contrast;
- fraction of very dark pixels;
- fraction of nearly saturated bright pixels.

These are what a future router can actually observe.

Do not give the router the true synthetic degradation label unless we are explicitly running an oracle/diagnostic experiment.

### 4. Record pipeline outcomes

Example row:

```text
sample_id
document_type
degradation
severity

blur_score
mean_brightness
contrast
dark_pixel_fraction
bright_pixel_fraction

ocr_correct
ocr_field_accuracy
ocr_confidence
ocr_latency_ms

donut_correct
donut_field_accuracy
donut_latency_ms
```

### 5. Build the oracle

For every sample, determine which pipeline would have been preferable if we magically knew the outcomes beforehand.

For example:

```text
OCR correct and cheaper -> OCR
OCR wrong, Donut correct -> Donut
both correct -> cheapest
both wrong -> neither succeeds
```

The oracle is **not deployable**.

It tells us the theoretical opportunity available to a router.

### 6. Analyze complementarity

Important questions:

- On how many samples does OCR succeed and Donut fail?
- On how many does Donut succeed and OCR fail?
- How often do both succeed?
- How often do both fail?
- Does one pipeline dominate the other?

If one pipeline is always both faster and more accurate, routing is not useful.

That itself would be an important experimental result.

## What we should have in hand

A CSV/Parquet file such as:

```text
results/benchmark.csv
```

plus plots showing:

```text
accuracy vs degradation severity
latency vs model
OCR vs Donut success matrix
```

## Expected result

We now have empirical evidence about where each path is useful.

This phase determines whether the adaptive-routing hypothesis is promising.

## Technologies

- Python;
- Pandas;
- NumPy;
- matplotlib;
- scikit-learn metrics where useful.

No serving system is needed yet.

## Done when

Every test sample has comparable OCR and Donut outcomes and we can compute the oracle-routing result.

---

# Phase 5b — Add a Stronger Expensive Path (contract v2)

**Added 2026-12-02** by [contract v2](EXPERIMENT_DESIGN.md#22-contract-version-2-2026-12-02),
after Phase 5 showed that Donut, the planned expensive path, was not more
accurate than OCR on unseen cards.

## Goal

Select, freeze, and benchmark a vision-language model (VLM) that is genuinely
more accurate than OCR, so that routing has a real accuracy/cost trade-off to
manage.

## Tasks

1. Choose openly licensed candidates that fit a 24 GB cloud GPU.
2. Develop the prompt on training cards only; record every revision.
3. Select on validation by a rule frozen in advance
   ([`vlm_selection_v1.json`](configs/vlm_selection_v1.json)); fine-tune only if
   no zero-shot candidate beats Always OCR.
4. Freeze `vlm_v1` with pinned revision, prompt, decoding, and weight hashes.
5. Run it on all 2,700 benchmark observations, re-rendered remotely and checked
   against Phase 5 pixel hashes; seal the test records by hash.
6. Extend the benchmark tables to three pipelines and the OCR/VLM pair.

## Done when

`vlm_v1` is frozen, its train/validation outcomes are in `results/benchmark_v2.csv`,
its test outputs are sealed, and the selection and benchmark reports, learning
notes, and guide are complete.

---

# Phase 6 — Build the Router

> **Contract v2:** routers are fitted for two pairs: v1 (OCR cheap, Donut
> expensive) and v2 (OCR cheap, VLM expensive). The OCR-first cascade below is
> implemented for both. See [contract 22.5](EXPERIMENT_DESIGN.md#225-routing-under-v2).

## Goal

Learn when to choose each pipeline.

Do not begin with neural routing.

Start with the simplest possible baselines.

## Experiments

### Router 0 — Always OCR

```text
every request -> OCR
```

### Router 1 — Always Donut

```text
every request -> Donut
```

### Router 2 — Simple threshold

Example:

```python
if blur_score > threshold:
    use_donut()
else:
    use_ocr()
```

### Router 3 — Simple learned model

Features might include:

```text
blur score
brightness
contrast
dark-pixel fraction
bright-pixel fraction
```

Candidate models:

- a depth-limited Decision Tree;
- optionally, Logistic Regression as an additional simple baseline.

The depth-limited Decision Tree is the required learned baseline because it is
small and easy to interpret. Neural routers and large ensembles are unnecessary
for v1.

### Router 4 — Confidence-aware cascade

Later:

```text
run OCR
   |
OCR confidence / validation
   |
high confidence -> accept
low confidence  -> Donut
```

This may outperform a router that only looks at image quality, but Donut fallbacks now pay both OCR and Donut cost.

That tradeoff is part of the experiment.

## Target variable

A simple formulation is:

```text
choose OCR
or
choose Donut
```

Training labels can be created from benchmark outcomes.

However, the objective should reflect cost as well as correctness.

For the first implementation, keep it simple:

> Prefer OCR when it is correct; choose Donut when OCR is wrong and Donut is correct.

Then evaluate how often this decision agrees with the oracle.

## Metrics

Compare routers on:

- field accuracy;
- percentage routed to Donut;
- average latency;
- oracle agreement;
- failure rate.

## What we should have in hand

A function such as:

```python
decision = router.predict(features)
```

returning:

```text
OCR
```

or:

```text
DONUT
```

## Expected result

A plot/table resembling:

| Strategy | Field Accuracy | Donut Usage | Mean Latency |
|---|---:|---:|---:|
| Always OCR | ... | 0% | ... |
| Always Donut | ... | 100% | ... |
| Threshold | ... | ... | ... |
| Learned Router | ... | ... | ... |
| Oracle | ... | ... | ... |

The important result is the **tradeoff**, not simply "router accuracy."

## Technologies

- scikit-learn;
- Pandas;
- NumPy;
- matplotlib.

A neural network is unnecessary unless simple models clearly fail.

## Done when

We have a routing policy that can be compared against:

- always OCR;
- always Donut;
- simple threshold;
- oracle.

---

# Phase 7 — Introduce System Load and Latency Constraints

## Goal

Move from offline model selection to a small serving experiment.

This is where the project gains its systems component.

## Important principle

Keep the serving architecture simple.

We do not need Kubernetes or an orchestration framework.

> **Changed by contract v2 (2026-12-02).** The original plan was one
> application on one consumer machine. Version 2 makes the serving experiment
> deliberately distributed, because routing between *nodes* is the systems
> question: a gateway on one cloud CPU node, OCR and VLM workers on separate
> Modal GPUs, and a load generator on another node, connected by plain HTTPS
> ([contract 22.6](EXPERIMENT_DESIGN.md#226-serving-contract)). The principle
> of simplicity still applies: no broker, mesh, or orchestrator, only small
> FastAPI apps and explicit timing at every hop.

## Initial architecture

```text
HTTP request
      |
      v
   FastAPI
      |
      v
    Router
    /    \
   OCR   Donut
    \     /
     v   v
   response
```

## Tasks

### 1. Expose one inference endpoint

For example:

```text
POST /extract
```

Request:

```text
image
```

Response:

```json
{
  "fields": {},
  "route": "ocr",
  "latency_ms": 0
}
```

### 2. Generate concurrent traffic

Use a simple load-testing tool.

Candidate:

- Locust;
- k6;
- or a custom async Python script.

Start simple.

### 3. Measure latency distribution

Record:

- p50;
- p95;
- p99.

Also separate:

```text
queue/wait time
model inference time
end-to-end latency
```

when practical.

### 4. Measure throughput

Requests per second completed successfully.

### 5. Increase concurrency

Example experiment:

```text
1 concurrent request
2
4
8
16
...
```

Stop when the machine clearly saturates.

### 6. Observe queueing

The expensive path may cause requests to wait even if its individual model inference time does not change.

This is why tail latency matters.

### 7. Add load information to routing

A later router may receive:

```text
image difficulty
OCR confidence
queue depth
recent latency
```

Do not begin with a complicated scheduler.

A rule is enough:

```python
if difficult_image and expensive_queue_is_small:
    use_donut()
else:
    use_ocr()
```

Then compare it against the load-unaware router.

## What we should have in hand

A small local service and benchmark scripts.

Example outputs:

```text
results/load_test_1.csv
results/load_test_4.csv
results/load_test_16.csv
```

## Expected result

Final experiments can answer:

- Does adaptive routing reduce expensive inference?
- Does it preserve accuracy?
- What happens as request concurrency rises?
- How do p95/p99 behave?
- Does considering system load improve tail latency?
- What accuracy is sacrificed, if any?

## Technologies

Start with:

- FastAPI;
- Python;
- PyTorch;
- Locust or k6;
- psutil;
- optional GPU monitoring if CUDA is available.

Only consider ONNX/TensorRT/Triton **after the basic experiments work**, and only if they solve a concrete problem.

They are not requirements.

## Done when

We can produce graphs such as:

```text
accuracy vs Donut usage
accuracy vs throughput
accuracy vs p99 latency
p99 latency vs concurrency
routing distribution vs concurrency
```

---

# Phase 8 — Final Experiments and Write-Up

## Goal

Turn the implementation into a coherent research result.

## Main comparisons

At minimum:

```text
Always OCR
Always Donut
Quality-threshold router
Learned router
Confidence-aware router (if implemented)
Load-aware router
Oracle
```

Not every advanced router is mandatory.

If time is limited, prioritize:

```text
Always OCR
Always Donut
Simple Router
Learned Router
Oracle
```

and one load-aware extension.

## Ablations

Possible simple questions:

- What happens without blur information?
- What happens without OCR confidence?
- Does routing help under clean images?
- Does routing help more under moderate degradation?
- At which degradation severity do both pipelines fail?
- How much does routing change p99 under load?

## Failure analysis

Inspect examples where:

- OCR fails but Donut succeeds;
- Donut fails but OCR succeeds;
- both fail;
- router selects the wrong path.

A handful of visual examples can be more informative than another complicated model.

## Final expected result

A final report should be able to make a statement in the form:

> Under the tested MIDV-2020 workload, adaptive routing retained approximately X of the stronger pipeline's field accuracy while reducing expensive-path usage by Y and changing p95/p99 latency by Z under the tested load.

The exact outcome may show routing is useful, only useful in specific degradation regimes, or not useful with the chosen models.

All are valid research findings.

---

# 8. Repository Structure

The current structure separates reusable code from research evidence:

```text
kyc-router/
├── README.md
├── PROJECT.md
├── EXPERIMENT_DESIGN.md
├── pyproject.toml
├── requirements/phaseN-recorded.txt # recorded environments per phase
├── .gitignore
│
├── data/
│   └── raw/                         # local, ignored
│
├── notebooks/
│   └── 01 ... 08                    # executed learning/research
│
├── src/
│   └── kyc_router/                  # three extractors (OCR, Donut, VLM), shared field/metric
│       │                            # functions, canonical images, degradations, quality
│       │                            # features, oracle, routing policies
│       └── serving/                 # wire encodings, worker node, gateway node
│
├── tests/                          # model-free checks
├── experiments/                    # explicit research runners
├── configs/                        # versioned policies and frozen model
├── splits/                         # identity-level assignment
├── results/                        # tracked benchmark, routing, test, and serving tables
├── docs/                           # phases, experiments, learning, guides
├── checkpoints/                    # local, ignored
└── outputs/                        # local runs, ignored (incl. sealed test records)
```

Let the structure grow as code becomes reusable. Serving code exists because
contract v2's Phase 7 needs it; node launchers for Modal and E2B stay in
`experiments/`, outside the package. See the
[documentation map](docs/README.md) for where new evidence belongs.

---

# 9. Technology Summary

| Area | Initial technology |
|---|---|
| Language | Python |
| Exploration | Jupyter |
| Images | OpenCV, Pillow |
| Arrays/data | NumPy, Pandas |
| Plots | matplotlib |
| OCR model | pretrained TrOCR or similarly simple OCR |
| OCR-free model | Donut |
| Deep learning | PyTorch |
| Model library | Hugging Face Transformers |
| Vision-language model (v2) | Qwen3-VL-4B-Instruct, zero-shot |
| Router | scikit-learn (fitting only); JSON policies at serving time |
| HTTP serving | FastAPI + uvicorn, httpx between nodes |
| Load testing | custom async load generator (`experiments/loadgen.py`) |
| GPU nodes (v2) | Modal (T4, L4, A10G), region-pinned |
| CPU nodes (v2) | E2B sandboxes (gateway, load generator) |
| Version control | Git + GitHub |

The guiding rule is:

> **Add technology only when the experiment requires it.**

---

# 10. What We Intentionally Avoid

This project can easily become too ambitious.

Avoid prematurely adding:

- Docker orchestration;
- Kubernetes;
- Redis queues;
- Kafka;
- Triton;
- Ray;
- custom CUDA kernels;
- distributed training;
- reinforcement learning;
- large neural routing models;
- complicated MLOps stacks.

These technologies may be interesting, but they are not necessary for answering the research question.

If the simple system produces meaningful results, it is already a successful project.

---

# 11. Six-Month Rough Schedule

This is a guide, not a deadline for each individual implementation.

| Period | Focus | Status |
|---|---|---|
| Weeks 1–2 | Phase 0–1: contract + MIDV exploration | Complete |
| Weeks 3–5 | Phase 2: image processing and rectification | Complete |
| Weeks 6–9 | Phase 3: OCR pipeline | Complete; frozen OCR package and validation parity verified |
| Weeks 10–14 | Phase 4: OCR-free pipeline | Complete; selected Donut path frozen and source/comparison verified |
| Weeks 15–17 | Phase 5: degradation benchmark | Complete; train/validation benchmark tracked, test sealed by hash |
| Weeks 18–20 | Phase 6: router (and 5b: VLM) | Complete; policies frozen, test evaluated once |
| Weeks 21–23 | Phase 7: load/latency experiments | Complete; served across Modal GPUs and E2B CPU nodes; E0–E5 recorded, E6–E7 not run (budget) |
| Week 24 | Phase 8: final analysis and write-up | Complete; final statement, ablations, failure gallery |

There should be flexibility.

The OCR-free model may consume more time than expected, while the OCR pipeline may be easier.

If Donut fine-tuning becomes disproportionately difficult on available hardware, reduce model/dataset scope rather than sacrificing the entire routing and systems experiment.

---

# 12. Immediate Next Step

The roadmap is complete:

```text
Phases 0–8 complete (2026-12-03); no phase in progress
```

A presentation [demo](docs/guides/class-demo.md) replays the recorded serving runs.

The [Phase 8 record](docs/phases/phase-8.md) states the final result and its
qualifications; the [Phase 7 record](docs/phases/phase-7.md) is the handoff for
the served system. The test split has been opened once and can no longer select
anything. Any follow-up that changes a model, feature, or policy needs a new
held-out split. Candidates the evidence points to, none of them started:

- a script validator ("Latin letters only") in the cascade's escalation check,
  which would catch the VLM's largest test error;
- out-of-fold routing labels, so learned routers do not inherit OCR's
  in-sample optimism;
- a second VLM node or a faster expensive model, the binding capacity limit in
  every served experiment.

---

# 13. Useful Starting References

- MIDV-2020 — official dataset page, University of La Rochelle
- MIDV-2020: A Comprehensive Benchmark Dataset for Identity Document Analysis
- OpenCV documentation for perspective transforms
- Hugging Face TrOCR documentation
- Donut: OCR-free Document Understanding Transformer
- Hugging Face Donut documentation
- scikit-learn documentation for simple classification models
- Dean & Barroso, *The Tail at Scale*
- Qwen3-VL model card and technical report (Qwen team)
- Modal documentation: GPU types, regions, and web endpoints
- Little, *A Proof for the Queuing Formula L = λW* (1961)
- Mitzenmacher, *The Power of Two Choices in Randomized Load Balancing* (2001)

These are references to consult as their corresponding phases begin. There is no need to read all of them before starting.
