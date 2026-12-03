"""Shared Modal runtime: container image, volumes, and exact remote rendering.

Every remote experiment uses the same image and recreates benchmark
observations from the exported canonical bases (experiments/export_bases.py)
with the unchanged Phase 5 render code. Each rendered image is checked against
the Phase 5 pixel hash, so remote and local evidence describe identical inputs.

Volumes (created once; see docs/guides/modal-usage.md):
    kyc-router-checkpoints  frozen ocr_v1 / donut_v1 weights at repo-relative paths
    kyc-router-data         /bases/<run>/ canonical bases (no reference values)
    kyc-router-models       downloaded VLM snapshots and trained adapters
"""

import json
from pathlib import Path

import modal

BASES_RUN = "20261202T234000342199Z"
PHASE5_RUN = "outputs/phase5_benchmark/20261127T113305588897Z"

checkpoints = modal.Volume.from_name("kyc-router-checkpoints")
data = modal.Volume.from_name("kyc-router-data")
models = modal.Volume.from_name("kyc-router-models", create_if_missing=True)
VOLUMES = {"/artifacts": checkpoints, "/data": data, "/models": models}

gpu_base = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.1", "torchvision==0.29.1",
                 index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.19.0", "numpy==2.5.3", "pillow==12.3.0",
                 "sentencepiece==0.2.2", "protobuf==7.36.2",
                 "opencv-python-headless==5.0.0.93", "pandas==3.0.5", "psutil==7.2.2",
                 "accelerate==1.16.0", "peft==0.22.0", "huggingface_hub==2.5.0",
                 "fastapi==0.165.0")  # serving nodes and the workload download endpoint
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
)


def add_sources(image: modal.Image) -> modal.Image:
    """Local files go last: Modal mounts them at start-up instead of rebuilding the image."""
    return (image.add_local_dir("configs", "/root/configs")
            .add_local_dir("splits", "/root/splits")
            .add_local_python_source("kyc_router", "experiments"))


gpu_image = add_sources(gpu_base)


def load_remote_bases(splits=None) -> dict:
    """Decode the exported bases inside a container and verify their pixel hashes."""
    import cv2

    from experiments.benchmark_data import pixel_sha256

    root = Path("/data/bases") / BASES_RUN
    bases = {}
    for entry in json.loads((root / "bases.json").read_text()):
        if splits is not None and entry["split"] not in splits:
            continue
        base = dict(entry)
        for source in ("template", "photo"):
            bgr = cv2.imread(str(root / entry[f"{source}_png"]), cv2.IMREAD_COLOR)
            base[source] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if pixel_sha256(base[source]) != entry[f"{source}_pixel_sha256"]:
                raise ValueError(f"Base pixel mismatch: {entry['identity_key']} {source}")
        bases[entry["identity_key"]] = base
    return bases


def render_checked(bases: dict, item: dict, expected_sha256: str, degradation: dict):
    """Render one observation and refuse to continue if it differs from Phase 5."""
    from experiments.benchmark_data import pixel_sha256, render

    image, _ = render(bases[item["identity_key"]], item, degradation)
    if pixel_sha256(image) != expected_sha256:
        raise ValueError(f"Rendered pixels differ from Phase 5: {item['observation_id']}")
    return image


def phase5_observations(root: Path) -> dict:
    """Local helper: observation_id -> Phase 5 observation row (includes pixel hash)."""
    path = root / PHASE5_RUN / "observations.jsonl"
    return {o["observation_id"]: o for o in map(json.loads, path.open())}
