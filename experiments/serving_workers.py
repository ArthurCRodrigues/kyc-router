"""Deploy pinned GPU worker nodes on Modal (contract 22.6).

    KYC_NODES=ocr_a,vlm_a KYC_REGION=us PYTHONPATH=src:. \
        uv run -p 3.13 --no-project --with modal==1.7.0 modal deploy -m experiments.serving_workers
    .venv/bin/modal app stop kyc-router-workers        # ALWAYS stop afterwards: warm GPUs bill per second

The deploying interpreter must be Python 3.13 like the image, because the node
functions are serialized (they are generated in a loop).

KYC_REGION pins the GPU containers to a Modal region or region group. Without
it Modal may place a container on another continent while its web endpoint
stays in us-east; the distributed-serving report measures exactly that. The
Phase 7 runs use the `us` group because no L4 was free in `us-east` that day.

Each node is a separate Modal function with exactly one container
(min_containers = max_containers = 1), kept warm for the whole session. Modal's
own autoscaler therefore cannot add capacity behind our back, and requests
queue inside our WorkerCore, where queue wait is measured. A node accepts many
concurrent inputs (``modal.concurrent``) but serves them one at a time.

Requests must carry the shared token stored in the Modal secret
``kyc-router-worker-token`` (key KYC_TOKEN).
"""

import os

import modal

from .modal_runtime import VOLUMES, add_sources, gpu_base

NODE_SPECS = {
    "ocr_a": ("ocr", "T4"), "ocr_b": ("ocr", "T4"),
    "vlm_a": ("vlm", "L4"), "vlm_b": ("vlm", "L4"),
    "vlm_x": ("vlm", "A10G"),  # heterogeneous node for the load-balancing experiment
}
NODES = [n for n in os.environ.get("KYC_NODES", "ocr_a,vlm_a").split(",") if n]
REGION = os.environ.get("KYC_REGION") or None
image = add_sources(gpu_base.env({"KYC_NODES": ",".join(NODES), "KYC_REGION": REGION or "",
                                  "KYC_APP": os.environ.get("KYC_APP", "kyc-router-workers")}))
# A separate app name lets one node be stopped on its own (failure injection).
app = modal.App(os.environ.get("KYC_APP", "kyc-router-workers"), image=image)
secret = modal.Secret.from_name("kyc-router-worker-token")


def build(node: str):
    import time

    started = time.perf_counter()
    import torch

    from kyc_router.serving.worker import WorkerCore, create_worker_app

    kind, _ = NODE_SPECS[node]
    torch.set_num_threads(4)
    if kind == "ocr":
        from kyc_router.ocr import load_pipeline
        pipeline = load_pipeline("/root/configs/ocr_pipeline_v1.json", device="cuda:0", artifact_root="/artifacts")
        extract = pipeline.extract
    else:
        from kyc_router.vlm import load_vlm_pipeline
        pipeline = load_vlm_pipeline("/root/configs/vlm_pipeline_v1.json", device="cuda:0", artifact_root="/models")
        extract = pipeline.extract
    loaded = time.perf_counter()
    import numpy as np
    warm = np.full((680, 1084, 3), 255, np.uint8)
    rect = {f: {"x": 10, "y": 10, "width": 100, "height": 30} for f in
            ("document_number", "surname", "given_names", "date_of_birth", "expiry_date", "nationality", "sex")}
    for _ in range(3):  # warm-up excluded from every measurement
        extract(warm, rect) if kind == "ocr" else extract(warm)
    label = f"{node}@{torch.cuda.get_device_name(0)}@{os.environ.get('MODAL_REGION', 'unknown-region')}"
    core = WorkerCore(extract, kind=kind, node=label, needs_rectangles=(kind == "ocr"))
    core.startup = {"import_and_load_s": loaded - started, "warmup_s": time.perf_counter() - loaded,
                    "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20}
    return create_worker_app(core, token=os.environ["KYC_TOKEN"])


def define(node: str):
    _, gpu = NODE_SPECS[node]

    @app.function(name=node, gpu=gpu, volumes=VOLUMES, secrets=[secret], min_containers=1, max_containers=1,
                  scaledown_window=300, timeout=3600, serialized=True, region=REGION)
    @modal.concurrent(max_inputs=256)
    @modal.asgi_app(label=f"kyc-{node.replace('_', '-')}")
    def node_app():
        return build(node)

    return node_app


for _node in NODES:
    globals()[_node] = define(_node)
