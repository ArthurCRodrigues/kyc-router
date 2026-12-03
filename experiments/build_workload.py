"""Render a serving workload on Modal and make it downloadable by the load-generator node.

    # 1. render: encoded card images plus field geometry, no reference values
    PYTHONPATH=src:. .venv/bin/modal run -m experiments.build_workload --split test --encoding png1
    # 2. publish the tarball behind the worker token (stop the app afterwards)
    PYTHONPATH=src:. .venv/bin/modal deploy -m experiments.build_workload
    .venv/bin/modal app stop kyc-router-files

Each observation of the chosen split is rendered remotely from the exported
canonical bases with the unchanged Phase 5 code and checked against its Phase 5
pixel hash, then encoded losslessly. The result is ``NNNN.bin`` files plus one
``workload.jsonl`` line per request (observation id, encoding, field
rectangles), packed into /data/workloads/<split>-<encoding>.tar on the data
volume. Rendering where the bases already live avoids pushing ~600 MB from a
home connection; the load-generator node downloads it at data-centre speed.

The load generator replays these bytes unchanged, so served outputs can be
compared with benchmark records. No reference value is read here.
"""

import io
import json
import tarfile

import modal

from .modal_runtime import VOLUMES, data, gpu_image

app = modal.App("kyc-router-files", image=gpu_image)
secret = modal.Secret.from_name("kyc-router-worker-token")


@app.function(volumes=VOLUMES, cpu=8, memory=8192, timeout=3600)
def build(split: str, encoding: str, items: list, seed: int) -> dict:
    import numpy as np

    from kyc_router.degradation import load_degradation_config
    from kyc_router.serving.wire import encode
    from .modal_runtime import load_remote_bases, render_checked

    degradation = load_degradation_config("/root/configs/controlled_degradations_v1.json")
    bases = load_remote_bases((split,))
    order = np.random.default_rng(seed).permutation(len(items))
    lines, sizes = [], []
    path = f"/data/workloads/{split}-{encoding}.tar"
    import os
    os.makedirs("/data/workloads", exist_ok=True)
    with tarfile.open(path, "w") as tar:
        def add(name, payload):
            info = tarfile.TarInfo(f"workload/{name}")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

        for n, index in enumerate(order):
            item = items[index]
            image = render_checked(bases, item, item["pixel_sha256"], degradation)
            payload = encode(image, encoding)
            name = f"{n:04d}.bin"
            add(name, payload)
            sizes.append(len(payload))
            rectangles = bases[item["identity_key"]]["rectangles"]
            lines.append({"file": name, "observation_id": item["observation_id"], "encoding": encoding,
                          "rectangles": json.dumps(rectangles, separators=(",", ":"))})
        meta = {"split": split, "encoding": encoding, "seed": seed, "observations": len(lines),
                "total_bytes": int(sum(sizes)), "median_bytes": float(np.median(sizes)),
                "pixel_hashes_checked": len(lines)}
        add("workload.jsonl", "".join(json.dumps(line) + "\n" for line in lines).encode())
        add("meta.json", json.dumps(meta, indent=2).encode())
    data.commit()
    return {**meta, "tar": path}


@app.function(volumes=VOLUMES, secrets=[secret], cpu=1)
@modal.fastapi_endpoint(method="GET", label="kyc-files")
def fetch(name: str, token: str):
    import os

    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    if token != os.environ["KYC_TOKEN"] or "/" in name or not name.endswith(".tar"):
        raise HTTPException(status_code=403)
    data.reload()
    return FileResponse(f"/data/workloads/{name}", media_type="application/x-tar")


@app.local_entrypoint()
def main(split: str = "test", encoding: str = "png1", seed: int = 2026):
    from .benchmark_data import observation_plan
    from .donut_workshop import ROOT, new_run, write_json
    from .modal_runtime import BASES_RUN, phase5_observations

    observations = phase5_observations(ROOT)
    keys = sorted({o["identity_key"] for o in observations.values() if o["split"] == split})
    items = []
    for key in keys:
        for item in observation_plan(key):
            item["pixel_sha256"] = observations[item["observation_id"]]["pixel_sha256"]
            items.append(item)
    meta = build.remote(split, encoding, items, seed)
    run = new_run("workloads")
    write_json(run / "meta.json", {**meta, "bases_run": BASES_RUN})
    print("RUN", run.relative_to(ROOT), json.dumps(meta))
