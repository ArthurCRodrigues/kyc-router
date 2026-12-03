# Application architecture

## Decision: a small Python package, three frozen extraction paths, and a small service

Phase 3 established the installable [`kyc_router`](../src/kyc_router/) package;
Phase 4 adds verified whole-card Donut inference and tagged-sequence parsing.
Both paths reuse the same field rules and scorer. Phase 5 adds the shared
canonical-image, degradation, quality-feature, and offline-oracle functions
used by the benchmark ([below](#phase-5-additions-benchmark-inputs-and-offline-routing-evaluation)). The [roadmap](../PROJECT.md)
still owns what comes next; the [experimental contract](../EXPERIMENT_DESIGN.md)
owns what the experiment means.

```text
Caller: canonical RGB image + seven canonical rectangles
                          |
                    OcrPipeline.extract
                          |
       crops → processor → TrOCR → raw text
                          |
                normalize → validate
                          |
          JSON-ready result, details, and timings
```

The caller prepares the canonical image. Phase 3 recognition does not load MIDV
images, find a document, rectify photographs, read identity labels, or choose a
route. Ground truth belongs to evaluation, never to the recognizer's inputs.

The Donut boundary is similarly explicit:

```text
Caller: canonical RGB image
             |
     DonutPipeline.extract
             |
PIL processor → full image encoder/decoder → raw tokens/sequence
             |
strict parse → shared normalize/validate → fields + raw evidence + timings
```

It receives no field rectangles, identity/reference, or training-feature cache.
The seven-key normalized `fields` mapping is convenient for callers; `raw_fields`
retains schema omissions/extras or `None` for structural failure so the shared
scorer does not lose failure evidence. Validators check shape/calendar rules;
neither extractor uses a lookup table or correction fallback.

## Files and responsibilities

| File | Responsibility |
|---|---|
| [`schema.py`](../src/kyc_router/schema.py) | Seven required names, inference order, and MIDV name mapping |
| [`geometry.py`](../src/kyc_router/geometry.py) | Validate image/rectangles, scale known boxes, and crop with the established padding |
| [`normalization.py`](../src/kyc_router/normalization.py) | Shared Unicode, whitespace, case, number, sex, and explicit date rules |
| [`validation.py`](../src/kyc_router/validation.py) | Simple `alb_id` field and date-order checks; no guessed corrections |
| [`ocr.py`](../src/kyc_router/ocr.py) | Verify/load local artifacts once and run seven sequential recognition calls |
| [`serialization.py`](../src/kyc_router/serialization.py) | Versioned task/field envelope, escaping, strict parsing, and explicit duplicate/truncation failures |
| [`donut.py`](../src/kyc_router/donut.py) | Verify local model/tokenizer/processor, run one whole-image generation, parse and return shared-rule results |
| [`evaluation.py`](../src/kyc_router/evaluation.py) | Exact Match, edit distance, CER, and complete-document scoring outside inference |
| [`canonical.py`](../src/kyc_router/canonical.py) | Phase 5: build the 1084 × 680 RGB input from a template (area resize) or a photo and its four corners (perspective warp) |
| [`degradation.py`](../src/kyc_router/degradation.py) | Phase 5: the frozen Phase 2 blur/downsampling/JPEG/exposure ladders, one family at a time, with contract metadata |
| [`quality.py`](../src/kyc_router/quality.py) | Phase 5: the five router-observable image-quality features and their CPU cost |
| [`oracle.py`](../src/kyc_router/oracle.py) | Phase 5: offline routing label, oracle, outcome categories, route-strategy scoring, identity bootstrap |
| [`vlm.py`](../src/kyc_router/vlm.py) | Contract v2: frozen prompt, chat template, greedy generation, strict JSON parse, shared normalize/validate for `vlm_v1` |
| [`routing.py`](../src/kyc_router/routing.py) | Phase 6: JSON routing policies (`always`, `threshold`, `tree`, `cascade`), one-request `route`, offline `predict_expensive`/`summarize_route`, tree conversion |
| [`serving/wire.py`](../src/kyc_router/serving/wire.py) | Phase 7: lossless image encodings (raw, zlib, PNG levels, WebP lossless) and timed decode |
| [`serving/worker.py`](../src/kyc_router/serving/worker.py) | Phase 7: one pipeline behind HTTP: explicit FIFO slot, queue-wait/service/handler timing, token check, `/echo` probe |
| [`serving/gateway.py`](../src/kyc_router/serving/gateway.py) | Phase 7: decode, features, policy, pool balancing, load-aware shedding, cascade, fallback, per-hop network accounting |

### Phase 5 additions: benchmark inputs and offline routing evaluation

```text
MIDV template / photo + doc_quad          (experiments/benchmark_data.py: dataset adapter)
        |
canonical.py → canonical RGB  ──► degradation.py (benchmark only, metadata never reaches a router)
        |                                   |
        +──────────── same pixels ──────────+
        |                    |                          |
 quality.py features   OcrPipeline.extract       DonutPipeline.extract
        |                    |                          |
        +──────── stored per observation (results/benchmark.csv) ───────+
                                     |
                 oracle.py: label, oracle, strategy summaries (offline only)
```

`canonical.py` reproduces the Phase 4 research loader byte for byte (170/170
train/validation images), so earlier results and the benchmark share one input
definition. `degradation.py` exposes an RGB API but reproduces notebook 3's BGR
pixels exactly, including JPEG's channel-order-sensitive encoder (tested).
`quality.py` is deliberately deployable: it is what a Phase 6 router may call on a
request. `oracle.py` is deliberately *not* an inference component. It reads
correctness and exists to score route choices offline. The existing extraction
modules were not modified. Phase 5 adds OpenCV to the core dependencies because
canonicalization and features run on the inference side.

`rectangles_from_template` is a small geometry adapter for existing VIA records.
It reads field names and rectangle coordinates, not their `value` transcriptions.
The pipeline itself receives the resulting canonical rectangles, not an annotation
record. This separates dataset conventions from recognition without inventing a
dataset framework.

### Contract v2 additions: a third path, routers, and a distributed service

```text
                    load generator (E2B CPU node)
                              | HTTPS + ingress token, lossless image bytes
                              v
                   gateway (E2B CPU node, serving/gateway.py)
        decode -> quality.py features -> routing.py policy -> pool + balancer
              |                                         |
     HTTPS + worker token                      HTTPS + worker token
              v                                         v
   OCR worker(s) (Modal T4)                 VLM worker(s) (Modal L4 / A10G)
   serving/worker.py + OcrPipeline          serving/worker.py + VlmPipeline
```

- **`VlmPipeline`** follows the same boundary as the other two paths: a
  canonical RGB image in; `fields`, `raw_fields`, validation, raw evidence, and
  timings out. It receives no rectangles or reference values. Its manifest
  (`configs/vlm_pipeline_v1.json`) pins the revision, prompt, decoding, and every
  weight file's SHA-256. Weights live in a Modal volume because they do not fit
  the local GPU.
- **Policies are data.** `routing.py` evaluates JSON policies and needs no
  scikit-learn at serving time; scikit-learn is used only to *fit* trees
  (`experiments/fit_routers.py`). The same `route` function serves requests
  and scores the benchmark offline, so the two cannot drift.
- **Serving is small on purpose.** One FastAPI app per worker, one per
  gateway, plain HTTP between them. There is no message broker, service mesh,
  or orchestrator. Load awareness uses the gateway's own outstanding-request
  counters, which equal the workers' queues because the gateway is their only
  client. Node launchers (Modal functions, E2B sandboxes) are research scripts
  in `experiments/`, not package code.

## Why these choices are enough

- **Functions for stateless operations.** Cropping and field rules have explicit
  arguments and return values. They are easy to read and test without a model.
- **One concrete class per expensive path.** `OcrPipeline` and `DonutPipeline` keep a processor,
  model, device, and fixed policy alive across requests. It does not reload
  weights for every document. There is no base pipeline class, plugin registry,
  dependency container, or abstract factory.
- **Composition, not inheritance.** The extraction method calls the small
  functions in order. That is the whole coordination mechanism.
- **Explicit policy and failures.** Loading verifies versioned local artifacts;
  a missing checkpoint fails rather than silently downloading or substituting
  another model. The caller chooses CPU or CUDA. Imports do not change global
  thread pools or allocate GPU memory.
- **Preserve measured behavior.** OCR retains float32, greedy
  decoding, maximum length 20, disabled KV caching, sequential field calls, and
  the established crop/normalization rules. Existing pandas scalar missing-value
  semantics are retained instead of introducing a new compatibility change.
  Profiling variants remain experiments, not hidden defaults.

Donut uses the saved PIL landscape processor, float32/eager generation, a trained
single task token, fixed greedy/cache/length settings, and strict `alb_id_tags_v1`
parsing. Values and artifact hashes belong in its versioned manifest. Direct
generation arguments override the checkpoint's forced-EOS default. Inference
always runs the whole encoder, even though training cached fixed encoder features.

Dataset adapters, optimizer/resource probes, training, source parity, and timing
remain explicit research scripts under `experiments/`. The historical
`donut_protocol.py` is retained as the extraction reference; the package imports
neither that module nor any notebook. Package imports allocate no GPU memory,
load no dataset/model, and impose no global thread settings.

The `src/` layout keeps importable code separate from notebooks and experiment
scripts. Installing the package makes tests exercise its package boundary rather
than relying on the repository's current directory. This follows the
[Python Packaging Authority's layout guidance](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/).

Inference uses both evaluation mode and `torch.inference_mode()`: they control
different behavior. Completed CUDA timings synchronize the device. These choices
follow [PyTorch's inference guidance](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html)
and its [synchronization API](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html).
The recognizer uses the documented
[VisionEncoderDecoder loading and generation interface](https://huggingface.co/docs/transformers/en/model_doc/vision-encoder-decoder).

## What is intentionally absent

Before contract v2 the package contained no router, HTTP server, queue, or
distributed worker. Those now exist only in the small forms described above.
Still intentionally absent: model training inside the package, a result cache,
autoscaling logic, retries across nodes, batching across requests, a scheduler
beyond the shedding rule, and any provider SDK (Modal and E2B are used only by
`experiments/` scripts). Training-time frozen features belong only to the
recorded research experiment, not the public inference API.

Historical notebooks retain their executed code and provenance. The new package
is checked against that behavior; notebook results are not retroactively
regenerated to make the refactor appear correct. See the
[Phase 3 delivery record](phases/phase-3.md) for the actual verification and
[OCR usage guide](guides/ocr-usage.md) for setup and calls.

The [Phase 4 record](phases/phase-4.md) and [Donut usage guide](guides/donut-usage.md)
cover the second path. The [comparison report](experiments/ocr-donut-comparison.md)
records exact reload/research/source parity, the shared input boundary, repeated
timings, and their limits. This is a comparator for later routing research,
not a production KYC service.
