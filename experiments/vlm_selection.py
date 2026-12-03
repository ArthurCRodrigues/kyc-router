"""Select the contract-v2 expensive path: zero-shot VLM candidates on Modal L4 GPUs.

    # 1. download candidate snapshots into the models volume (CPU only, once)
    PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection::download
    # 2. prompt development on training identities (clean template + photo)
    PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection --stage prompt_development \
        --candidates qwen3_vl_8b,qwen3_vl_4b,glm_ocr
    # 3. selection on all validation observations
    PYTHONPATH=src:. .venv/bin/modal run -m experiments.vlm_selection --stage selection \
        --candidates qwen3_vl_8b,qwen3_vl_4b,glm_ocr

Rules come from configs/vlm_selection_v1.json. Every observation is re-rendered
remotely and checked against its Phase 5 pixel hash. Outputs are written under
outputs/vlm_selection/<run>/ and scored locally with the project's metric code.
Test identities are never loaded.
"""

import json
import os
import time

import modal

from .modal_runtime import VOLUMES, gpu_image, load_remote_bases, models, render_checked

CONFIG = "configs/vlm_selection_v1.json"
app = modal.App("kyc-router-vlm-selection", image=gpu_image)


def snapshot_dir(candidate: dict):
    from pathlib import Path
    return Path("/models/hf") / candidate["model_id"].replace("/", "__") / candidate["revision"]


@app.function(volumes=VOLUMES, timeout=3600, cpu=4, memory=8192)
def download(keys: str = "qwen3_vl_8b,qwen3_vl_4b,glm_ocr"):
    from huggingface_hub import snapshot_download

    config = json.load(open(f"/root/{CONFIG}"))
    for key in keys.split(","):
        candidate = config["candidates"][key]
        target = snapshot_dir(candidate)
        if (target / "config.json").exists():
            print("present", key, flush=True)
            continue
        start = time.perf_counter()
        snapshot_download(candidate["model_id"], revision=candidate["revision"], local_dir=target)
        models.commit()
        print("downloaded", key, round(time.perf_counter() - start, 1), "s", flush=True)


@app.cls(gpu="L4", volumes=VOLUMES, timeout=3600, max_containers=3, scaledown_window=60)
class Candidate:
    key: str = modal.parameter()
    prompt_id: str = modal.parameter()

    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from kyc_router.degradation import load_degradation_config
        from kyc_router.vlm import VlmPipeline, build_prompt

        torch.set_num_threads(4)
        config = json.load(open(f"/root/{CONFIG}"))
        candidate = config["candidates"][self.key]
        path = snapshot_dir(candidate)
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16)
        generation = dict(config["generation"])
        generation["eos_token_id"] = model.generation_config.eos_token_id
        generation["pad_token_id"] = processor.tokenizer.pad_token_id
        self.pipeline = VlmPipeline(processor, model, prompt=build_prompt(config["prompts"][self.prompt_id]),
                                    generation=generation, device="cuda:0")
        self.load_seconds = time.perf_counter() - start
        self.bases = load_remote_bases(("train", "validation"))
        self.degradation = load_degradation_config("/root/configs/controlled_degradations_v1.json")
        clean = next(iter(self.bases.values()))["template"]
        for _ in range(2):  # warm-up, excluded from measurements
            self.pipeline.extract(clean)

    @modal.method()
    def run(self, items: list) -> list:
        import torch

        out = []
        for item in items:
            image = render_checked(self.bases, item, item["pixel_sha256"], self.degradation)
            torch.cuda.reset_peak_memory_stats()
            r = self.pipeline.extract(image)
            out.append({
                "observation_id": item["observation_id"], "identity_key": item["identity_key"],
                "split": item["split"], "candidate": self.key, "prompt_id": self.prompt_id,
                "raw_fields": r["raw_fields"], "fields": r["fields"], "validation": r["validation"],
                "raw_sequence": r["raw_sequence"], "structural_failure": r["parse"]["structural_failure"],
                "parse_reason": r["parse"]["reason"], "generated_tokens": len(r["generated_token_ids"]),
                "prompt_tokens": r["prompt_tokens"], "eos_emitted": r["eos_emitted"],
                "length_limit_reached_without_eos": r["length_limit_reached_without_eos"],
                "inference_latency_ms": r["inference_latency_ms"], "end_to_end_latency_ms": r["latency_ms"],
                "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
                "gpu": torch.cuda.get_device_name(0), "container": os.environ.get("MODAL_TASK_ID"),
                "model_load_seconds": self.load_seconds,
            })
        return out


def plan(stage: str, root) -> list:
    import numpy as np

    from experiments.benchmark_data import observation_plan, read_manifest
    from experiments.modal_runtime import phase5_observations

    observations = phase5_observations(root)
    manifest = read_manifest()
    split = {"prompt_development": "train", "selection": "validation"}[stage]
    keys = manifest.loc[manifest.split == split, "identity_key"].tolist()
    items = [i for k in keys for i in observation_plan(k)]
    if stage == "prompt_development":
        items = [i for i in items if i["family"] == "none"]
    for item in items:
        item["split"] = split
        item["pixel_sha256"] = observations[item["observation_id"]]["pixel_sha256"]
    order = np.random.default_rng(2026).permutation(len(items))
    return [items[i] for i in order]


def score(records: list, observations: dict) -> dict:
    """Per-candidate summary with raw counts, using the shared scoring code."""
    import numpy as np

    from experiments.build_benchmark import load_references
    from kyc_router.evaluation import score_document

    splits = sorted({r["split"] for r in records})
    references = load_references(tuple(splits))
    summary = {}
    for record in records:
        fields, document = score_document(references[record["identity_key"]], record["raw_fields"])
        record["per_field_exact_match"] = {f["field"]: bool(f["normalized_exact_match"]) for f in fields}
        record["correct_field_count"] = sum(record["per_field_exact_match"].values())
        record["character_edits"] = sum(f["edit_distance"] for f in fields)
        record["reference_characters"] = sum(f["reference_characters"] for f in fields)
        record["document_exact_match"] = document["document_exact_match"]
        meta = observations[record["observation_id"]]
        group = ("photo" if meta["base_source"] == "photo"
                 else "clean_template" if meta["severity"] == 0 else "synthetic")
        record["group"] = group
    for key in sorted({(r["candidate"], r["prompt_id"]) for r in records}):
        rows = [r for r in records if (r["candidate"], r["prompt_id"]) == key]
        entry = {}
        for name, chosen in (("all", rows), ("controlled_template", [r for r in rows if r["group"] != "photo"]),
                             ("clean_template", [r for r in rows if r["group"] == "clean_template"]),
                             ("photo", [r for r in rows if r["group"] == "photo"])):
            if not chosen:
                continue
            correct = sum(r["correct_field_count"] for r in chosen)
            entry[name] = {
                "observations": len(chosen), "correct_fields": correct, "field_samples": 7 * len(chosen),
                "macro_field_em": correct / (7 * len(chosen)),
                "cer": sum(r["character_edits"] for r in chosen) / sum(r["reference_characters"] for r in chosen),
                "document_em": sum(r["document_exact_match"] for r in chosen) / len(chosen),
                "structural_failures": sum(r["structural_failure"] for r in chosen),
                "median_end_to_end_ms": float(np.median([r["end_to_end_latency_ms"] for r in chosen])),
            }
        entry["per_field_em"] = {f: sum(r["per_field_exact_match"][f] for r in rows) / len(rows)
                                 for f in rows[0]["per_field_exact_match"]}
        entry["peak_cuda_mib"] = max(r["peak_cuda_mib"] for r in rows)
        entry["model_load_seconds"] = rows[0]["model_load_seconds"]
        entry["gpu"] = rows[0]["gpu"]
        summary["/".join(key)] = entry
    return summary


@app.local_entrypoint()
def main(stage: str = "prompt_development", candidates: str = "qwen3_vl_8b,qwen3_vl_4b,glm_ocr",
         prompt: str = "", chunks: int = 3):
    from experiments.donut_workshop import ROOT, new_run, write_json
    from experiments.modal_runtime import phase5_observations

    config = json.load(open(ROOT / CONFIG))
    items = plan(stage, ROOT)
    run = new_run("vlm_selection")
    write_json(run / "request.json", {"stage": stage, "candidates": candidates, "prompt_override": prompt,
                                      "observations": len(items), "config": config})
    print("RUN", run.relative_to(ROOT), "stage", stage, "observations", len(items), flush=True)
    records = []
    for key in candidates.split(","):
        prompt_id = prompt or config["candidates"][key]["prompt"]
        worker = Candidate(key=key, prompt_id=prompt_id)
        parts = [items[i::chunks] for i in range(chunks)]
        start = time.perf_counter()
        for part in worker.run.map(parts):
            records.extend(part)
        print(key, prompt_id, "done in", round(time.perf_counter() - start, 1), "s", flush=True)
        with (run / "records.jsonl").open("w") as handle:
            for r in records:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = score(records, phase5_observations(ROOT))
    with (run / "records.jsonl").open("w") as handle:
        for r in records:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(run / "summary.json", summary)
    for key, entry in summary.items():
        print(key, {g: (round(100 * entry[g]["macro_field_em"], 2), entry[g]["correct_fields"],
                        entry[g]["field_samples"], entry[g]["structural_failures"],
                        round(entry[g]["median_end_to_end_ms"]))
                    for g in ("controlled_template", "clean_template", "photo") if g in entry}, flush=True)
    print("RUN", run.relative_to(ROOT), flush=True)
