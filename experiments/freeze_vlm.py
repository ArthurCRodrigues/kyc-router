"""Freeze the selected VLM candidate as vlm_v1: pin revision, prompt, decoding, weight hashes.

    PYTHONPATH=src:. .venv/bin/modal run -m experiments.freeze_vlm --candidate qwen3_vl_8b --prompt p1_en \
        --selection-run outputs/vlm_selection/<run>

The weights stay in the Modal volume (they do not fit the project's local GPU);
the manifest lists the SHA-256 of every file so load_vlm_pipeline refuses any
altered or partial snapshot, exactly like the ocr_v1 and donut_v1 manifests.
"""

import json
import time

import modal

from .modal_runtime import VOLUMES, gpu_image
from .vlm_selection import CONFIG, snapshot_dir

app = modal.App("kyc-router-freeze-vlm", image=gpu_image)


@app.function(volumes=VOLUMES, timeout=1800, cpu=4)
def hash_snapshot(candidate: dict) -> dict:
    import hashlib

    root = snapshot_dir(candidate)
    hashes = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            with path.open("rb") as handle:
                hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"relative_path": str(root.relative_to("/models")), "hashes": hashes}


@app.local_entrypoint()
def main(candidate: str, prompt: str, selection_run: str):
    from experiments.donut_workshop import ROOT, write_json
    from kyc_router.schema import REQUIRED_FIELDS

    config = json.load(open(ROOT / CONFIG))
    spec = config["candidates"][candidate]
    snapshot = hash_snapshot.remote(spec)
    manifest = {
        "pipeline_version": "vlm_v1",
        "frozen": time.strftime("%Y-%m-%d", time.gmtime()),
        "selected_by": {"procedure": CONFIG, "evidence_run": selection_run, "candidate": candidate},
        "model_id": spec["model_id"], "revision": spec["revision"], "license": spec["license"],
        "document_type": "alb_id", "required_fields": list(REQUIRED_FIELDS), "canonical_size": [1084, 680],
        "color": "RGB", "pixel_dtype": "uint8", "precision": spec["precision"], "batch_size": 1,
        "prompt_id": prompt, "prompt_template": config["prompts"][prompt],
        "generation": dict(config["generation"]),
        "parser": "kyc_router.vlm.parse_json_fields (one JSON object, one optional code fence, no repair)",
        "normalization_version": "v1", "validation_version": "alb_id_v1",
        "checkpoint_relative_path": snapshot["relative_path"],
        "artifact_root_note": "Relative to the kyc-router-models Modal volume mounted at /models.",
        "checkpoint_files_sha256": snapshot["hashes"],
        "contamination_note": "A pretrained VLM may have seen public MIDV-2020 images; this cannot be ruled out.",
    }
    write_json(ROOT / "configs/vlm_pipeline_v1.json", manifest)
    print("FROZEN configs/vlm_pipeline_v1.json", len(snapshot["hashes"]), "files")
