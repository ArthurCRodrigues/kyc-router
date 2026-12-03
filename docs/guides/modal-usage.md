# Running the project on Modal GPUs

Contract v2 runs the vision-language model and the serving workers on
[Modal](https://modal.com), a serverless GPU platform. This guide covers setup,
where artifacts live, how to reproduce each remote step, and how to avoid
paying for idle GPUs. Concepts: [distributed serving](../learning/distributed-serving.md).

## One-time setup

```bash
.venv/bin/python -m pip install modal          # client (recorded in requirements/)
.venv/bin/modal token new                      # browser login; writes ~/.modal.toml
```

GPU functions require a payment method on the Modal account, even when usage
stays inside the plan's monthly free credit. Without one, the first GPU call
fails with `Please add a payment method to use T4 GPU functions.`

All commands run from the repository root with `PYTHONPATH=src:.`, so that
Modal can package `kyc_router` and `experiments` into the container image.

## What lives where

| Modal object | Contents | Created by |
|---|---|---|
| volume `kyc-router-checkpoints` | frozen `ocr_v1` and `donut_v1` weights at their repo-relative paths | `modal volume put` (below) |
| volume `kyc-router-data` | `/bases/<run>/`: 200 canonical base images + geometry, **no reference values** | [`export_bases.py`](../../experiments/export_bases.py) |
| volume `kyc-router-models` | `/hf/<model>/<revision>/`: downloaded VLM snapshots | [`vlm_selection.py::download`](../../experiments/vlm_selection.py) |
| secret `kyc-router-worker-token` | `KYC_TOKEN`, the shared header token workers require | `modal secret create` (below) |
| volume `kyc-router-data`, `/workloads/` | `<split>-png1.tar`: encoded serving workloads (no reference values) | [`build_workload.py`](../../experiments/build_workload.py) |

The container image (Python 3.13, `torch 2.14.1+cu130`, `transformers 5.19.0`)
is defined once in [`modal_runtime.py`](../../experiments/modal_runtime.py).
Remote code re-renders benchmark observations from the bases with the
unchanged Phase 5 code and refuses any image whose pixel hash differs from
Phase 5.

```bash
.venv/bin/modal volume create kyc-router-checkpoints
.venv/bin/modal volume put kyc-router-checkpoints \
    checkpoints/phase3_finetuning/20261012T230738117335Z/joint/best \
    /checkpoints/phase3_finetuning/20261012T230738117335Z/joint/best
.venv/bin/modal volume put kyc-router-checkpoints \
    checkpoints/phase4_finetuning/20261015T122657718426Z/best \
    /checkpoints/phase4_finetuning/20261015T122657718426Z/best

PYTHONPATH=src:. .venv/bin/python -m experiments.export_bases
.venv/bin/modal volume create kyc-router-data
.venv/bin/modal volume put kyc-router-data outputs/benchmark_bases/<run> /bases/<run>
```

## Reproducing the remote steps

| Step | Command | Evidence |
|---|---|---|
| Feasibility (T4 parity and latency) | `modal run -m experiments.modal_feasibility` | [report](../experiments/modal-feasibility.md) |
| Download VLM candidates | `modal run -m experiments.vlm_selection::download` | volume listing |
| Prompt development / selection | `modal run -m experiments.vlm_selection --stage prompt_development` (or `selection`) | [VLM selection](../experiments/vlm-selection.md) |
| Freeze `vlm_v1` | `modal run -m experiments.freeze_vlm --candidate ... --prompt ... --selection-run ...` | [`vlm_pipeline_v1.json`](../../configs/vlm_pipeline_v1.json) |
| VLM benchmark (all 2,700 observations) | `modal run -m experiments.run_vlm_benchmark` | [VLM benchmark](../experiments/vlm-benchmark.md) |
| Serving workload (rendered remotely) | `modal run -m experiments.build_workload --split test` | `outputs/workloads/<run>/meta.json` |
| Worker nodes for serving | see [Serving nodes](#serving-nodes) | [serving report](../experiments/distributed-serving.md) |
| Cold starts | `python -m experiments.cold_start ocr_a vlm_a` | [serving report](../experiments/distributed-serving.md) |

Prefix each `modal` command with `PYTHONPATH=src:. .venv/bin/`.

## Serving nodes

The serving tokens are generated locally, kept in ignored
`outputs/serving/tokens.json`, and never printed:

```bash
umask 077
.venv/bin/python -c "import secrets,json; json.dump({'worker_token': secrets.token_urlsafe(32),
    'admin_token': secrets.token_urlsafe(32)}, open('outputs/serving/tokens.json','w'))"
T=$(.venv/bin/python -c "import json;print(json.load(open('outputs/serving/tokens.json'))['worker_token'])")
.venv/bin/modal secret create kyc-router-worker-token "KYC_TOKEN=$T" >/dev/null
```

GPU workers are deployed with a **Python 3.13 client**, because the node
functions are serialized and the image runs 3.13:

```bash
KYC_NODES=ocr_a,vlm_a KYC_REGION=us PYTHONPATH=src:. \
    uv run -p 3.13 --no-project --with modal==1.7.0 modal deploy -m experiments.serving_workers
```

- `KYC_NODES` picks nodes from `NODE_SPECS` in
  [`serving_workers.py`](../../experiments/serving_workers.py): `ocr_a`, `ocr_b`
  (T4), `vlm_a`, `vlm_b` (L4), `vlm_x` (A10G).
- `KYC_REGION` pins the containers. **Without it, Modal placed a "us-east"
  endpoint's GPU in ap-southeast**, adding about 430 ms per request (see the
  [serving report](../experiments/distributed-serving.md)). Pinning costs a
  region multiplier; see [`serving_prices_v1.json`](../../configs/serving_prices_v1.json).
- **A pinned region can run out of a GPU type.** On 2026-12-03 no L4 was
  scheduled in `us-east` for over 13 minutes (the container stayed `Pending`
  and the endpoint answered 303 after 150 s). `KYC_REGION=us` (the US region
  group) placed it in `us-central` within a minute. Check placement with
  `serving_cluster.py stats`, which reads every worker's `/stats` node label.
- `KYC_APP` deploys nodes under another app name, so one node can be stopped
  alone (failure injection).

The CPU side (gateway and load generator) runs on E2B and is driven by
[`serving_cluster.py`](../../experiments/serving_cluster.py) with
`E2B_API_KEY` in the environment; its docstring lists every command. The load
generator downloads the workload tarball from the token-protected
`kyc-router-files` endpoint, deployed with
`modal deploy -m experiments.build_workload`.

A typical session:

```bash
C="$HOME/.claude/skills/sandbox-providers/scripts/with_creds.py e2b --"   # injects E2B_API_KEY
$C uv run -q experiments/serving_cluster.py up --workers outputs/serving/workers-main.json
$C uv run -q experiments/serving_cluster.py stats                  # where did each GPU land?
$C uv run -q experiments/serving_cluster.py probe e0-network probe-main
$C python3 experiments/serving_sweep.py e3                       # one preregistered experiment
$C uv run -q experiments/serving_cluster.py fetch validation-png1.tar workload-validation
$C uv run -q experiments/serving_cluster.py down
```

`sync` uploads changed node code and `restart` restarts the gateway with its
original settings. `refresh` pauses and resumes both sandboxes, which resets
E2B's one-hour limit; the sweep script does this before every run.

## Controlling cost

- **Ephemeral runs** (`modal run`) stop their containers when the command
  ends; `scaledown_window` keeps a container idle for at most 60 s.
- **Deployed workers** (`modal deploy`) use `min_containers=1`, so they bill
  every second until stopped. Always finish a serving session with:

  ```bash
  .venv/bin/modal app stop kyc-router-workers
  .venv/bin/modal app stop kyc-router-files
  .venv/bin/modal app list            # confirm nothing is "deployed" or running
  ```

- List prices used in reports are versioned in
  [`serving_prices_v1.json`](../../configs/serving_prices_v1.json) (T4 ≈ $0.59/h,
  L4 ≈ $0.80/h, A10G ≈ $1.10/h, GPU only). The Starter plan includes $30 of
  compute per month.
- More containers shorten wall time but not cost: 8 L4s for 40 minutes cost
  the same as 1 L4 for 5.3 hours.
- **Stop between experiments, not only at the end.** On 2026-12-03 a T4, an
  L4, and an A10G stayed deployed and idle for about 8.5 hours after E5,
  because a background wait loop (`while pgrep -f 'serving_sweep.py e5'`)
  matched its own command line and never finished. Idle hours used the rest of
  the month's $30 credit and $2.34 was billed; E6 and E7 were dropped as a
  result. Wait on a process by PID (`while kill -0 "$PID"`), stop the apps as
  soon as a run ends, and check `.venv/bin/modal billing summary` before
  starting more GPU work.

## Pitfalls

- **Autoscaling hides queueing.** Serving experiments pin each node to exactly
  one container (`min_containers = max_containers = 1`), as contract 22.6
  requires.
- **Cold starts are large.** Container start plus loading weights took 31 s
  for OCR and Donut in the feasibility probe. The VLM node's cold start was not
  measured (E7 was not run). Warm nodes before measuring.
- **Web endpoints stop waiting after 150 s.** A request still running then gets
  an HTTP 303 redirect to a result URL, while the function keeps running.
  Clients that do not follow redirects see an error; in E4 the gateway turned
  each one into an OCR fallback. Keep your own timeouts below 150 s or follow the
  redirect ([Modal docs](https://modal.com/docs/guide/webhook-timeouts)).
- **Placement is not the URL.** A web endpoint's URL names its routing region;
  the container can run elsewhere. Workers report `MODAL_REGION` in their node
  label, and every served response carries it.
- **Python version.** The image uses Python 3.13; the local environment uses
  3.14. Arguments cross the boundary as plain bytes, strings, and dicts, so
  the difference does not matter for `modal run`. Deploying the serialized
  worker functions does need a 3.13 client (above).
- **Image layers.** Local files must be added last (`add_sources` in
  [`modal_runtime.py`](../../experiments/modal_runtime.py)); Modal refuses a
  build step after `add_local_*`.
- **Data stays out of code.** Weights and images are in volumes, not baked into
  images, and no reference value strings are ever uploaded.
