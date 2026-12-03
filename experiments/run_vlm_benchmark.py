"""Run the frozen vlm_v1 pipeline on every Phase 5 benchmark observation (contract 22.7).

    PYTHONPATH=src:. .venv/bin/modal run -m experiments.run_vlm_benchmark

Inference only, like experiments/run_benchmark.py: nothing is scored here.
Observations are re-rendered remotely from the exported canonical bases and must
match the Phase 5 pixel hashes. Each container serves batch-size-one requests
sequentially on its own GPU, so per-request latency is not shared between
requests; the container id is recorded with every row.

Writes outputs/vlm_benchmark/<run>/:
    development_records.jsonl     train + validation outputs
    sealed_test/records.jsonl     test outputs (do not open; see SEALED.json)
    SEALED.json, completion.json, request.json
"""

import hashlib
import json
import os
import time

import modal

from .modal_runtime import PHASE5_RUN, VOLUMES, gpu_image, load_remote_bases, render_checked

MANIFEST = "configs/vlm_pipeline_v1.json"
CONTAINERS = 8
WARMUPS = 3
app = modal.App("kyc-router-vlm-benchmark", image=gpu_image)


@app.cls(gpu="L4", volumes=VOLUMES, timeout=7200, max_containers=CONTAINERS, scaledown_window=60)
class Worker:
    @modal.enter()
    def load(self):
        import torch

        from kyc_router.degradation import load_degradation_config
        from kyc_router.vlm import load_vlm_pipeline

        torch.set_num_threads(4)
        start = time.perf_counter()
        self.pipeline = load_vlm_pipeline(f"/root/{MANIFEST}", device="cuda:0", artifact_root="/models")
        self.load_seconds = time.perf_counter() - start
        self.bases = load_remote_bases(None)
        self.degradation = load_degradation_config("/root/configs/controlled_degradations_v1.json")
        warm = [b for b in self.bases.values() if b["split"] == "train"][:WARMUPS]
        for base in warm:
            self.pipeline.extract(base["template"])

    @modal.method()
    def run(self, items: list) -> list:
        import torch

        out = []
        for item in items:
            image = render_checked(self.bases, item, item["pixel_sha256"], self.degradation)
            r = self.pipeline.extract(image)
            out.append({
                "observation_id": item["observation_id"], "identity_key": item["identity_key"],
                "split": item["split"], "pipeline": "vlm", "run_position": item["run_position"],
                "raw_fields": r["raw_fields"], "fields": r["fields"], "validation": r["validation"],
                "raw_sequence": r["raw_sequence"], "structural_failure": r["parse"]["structural_failure"],
                "parse_reason": r["parse"]["reason"], "generated_tokens": len(r["generated_token_ids"]),
                "prompt_tokens": r["prompt_tokens"], "eos_emitted": r["eos_emitted"],
                "length_limit_reached_without_eos": r["length_limit_reached_without_eos"],
                "inference_latency_ms": r["inference_latency_ms"], "end_to_end_latency_ms": r["latency_ms"],
                "gpu": torch.cuda.get_device_name(0), "container": os.environ.get("MODAL_TASK_ID"),
                "model_load_seconds": self.load_seconds,
            })
        return out


def sha(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@app.local_entrypoint()
def main():
    import numpy as np

    from experiments.benchmark_data import observation_plan, read_manifest
    from experiments.donut_workshop import ROOT, new_run, write_json
    from experiments.modal_runtime import phase5_observations

    observations = phase5_observations(ROOT)
    manifest = read_manifest()
    splits = dict(zip(manifest.identity_key, manifest.split))
    items = [i for key in sorted(splits) for i in observation_plan(key)]
    assert len(items) == 2700
    order = np.random.default_rng(2026).permutation(len(items)).tolist()
    items = [items[i] for i in order]
    for position, item in enumerate(items):
        item.update(split=splits[item["identity_key"]], run_position=position,
                    pixel_sha256=observations[item["observation_id"]]["pixel_sha256"])

    run = new_run("vlm_benchmark")
    write_json(run / "request.json", {
        "manifest": MANIFEST, "manifest_sha256": sha(ROOT / MANIFEST), "phase5_run": PHASE5_RUN,
        "containers": CONTAINERS, "warmups_per_container": WARMUPS, "observations": len(items), "seed": 2026})
    print("RUN", run.relative_to(ROOT), flush=True)
    start = time.perf_counter()
    records = []
    parts = [items[i::CONTAINERS * 6] for i in range(CONTAINERS * 6)]
    for part in Worker().run.map(parts):
        records.extend(part)
        print("records", len(records), "elapsed_s", round(time.perf_counter() - start), flush=True)
    records.sort(key=lambda r: r["run_position"])
    assert len(records) == 2700 and len({r["observation_id"] for r in records}) == 2700

    (run / "sealed_test").mkdir()
    with (run / "development_records.jsonl").open("w") as dev, (run / "sealed_test/records.jsonl").open("w") as test:
        for r in records:
            (test if r["split"] == "test" else dev).write(json.dumps(r, ensure_ascii=False) + "\n")
    sealed = run / "sealed_test/records.jsonl"
    write_json(run / "SEALED.json", {
        "file": "sealed_test/records.jsonl", "sha256": sha(sealed),
        "rows": sum(1 for _ in sealed.open()), "observations": 405,
        "rule": "Not opened or scored until every v1 and v2 routing policy is frozen (contract 22.7)."})
    write_json(run / "completion.json", {
        "wall_seconds": time.perf_counter() - start, "records": len(records),
        "containers": sorted({r["container"] for r in records}),
        "development_sha256": sha(run / "development_records.jsonl")})
    print("DONE", run.relative_to(ROOT), flush=True)
