"""Feasibility probe: can a Modal GPU container serve the frozen pipelines?

    PYTHONPATH=src:. .venv/bin/modal run -m experiments.modal_feasibility

Question: before designing distributed worker nodes on Modal, does a remote GPU
container (1) load the frozen ocr_v1/donut_v1 checkpoints with their manifest
hashes verified, (2) reproduce the Phase 5 outputs exactly on the same pixels,
and (3) at what inference and round-trip latency?

Procedure: a seeded sample of validation observations is rendered locally with
the Phase 5 code, checked against the recorded pixel hash, PNG-encoded
(lossless), and sent to one T4 container. The container runs both pipelines
and returns compact records. Locally, outputs are compared with the Phase 5
development records of run 20261127T113305588897Z, and timings are saved under
outputs/modal_feasibility/<run>/. Validation only; test stays sealed.

One-time setup (weights are uploaded to a Modal Volume, never baked into code):
    .venv/bin/modal volume create kyc-router-checkpoints
    .venv/bin/modal volume put kyc-router-checkpoints \
        checkpoints/phase3_finetuning/20261012T230738117335Z/joint/best \
        /checkpoints/phase3_finetuning/20261012T230738117335Z/joint/best
    .venv/bin/modal volume put kyc-router-checkpoints \
        checkpoints/phase4_finetuning/20261015T122657718426Z/best \
        /checkpoints/phase4_finetuning/20261015T122657718426Z/best
"""

import json
import time

import modal

GPU = "T4"
SAMPLE_SIZE = 24
WARMUPS = 3
SEED = 2026
PHASE5_RUN = "outputs/phase5_benchmark/20261127T113305588897Z"
VOLUME = modal.Volume.from_name("kyc-router-checkpoints")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.1", "torchvision==0.29.1",
                 index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("transformers==5.19.0", "numpy==2.5.3", "pillow==12.3.0",
                 "sentencepiece==0.2.2", "protobuf==7.36.2",
                 "opencv-python-headless==5.0.0.93",
                 # Only so the remote side can reuse run_benchmark.compact unchanged.
                 "pandas==3.0.5", "psutil==7.2.2")
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_dir("configs", "/root/configs")
    .add_local_python_source("kyc_router", "experiments")
)
app = modal.App("kyc-router-feasibility", image=image)


@app.cls(gpu=GPU, volumes={"/artifacts": VOLUME}, max_containers=1, scaledown_window=60, timeout=1800)
class Worker:
    @modal.enter()
    def load(self):
        import torch
        from kyc_router.donut import load_donut_pipeline
        from kyc_router.ocr import load_pipeline

        torch.set_num_threads(4)
        start = time.perf_counter()
        # Manifest hashes are verified against the uploaded weights before loading.
        self.ocr = load_pipeline("/root/configs/ocr_pipeline_v1.json", device="cuda:0", artifact_root="/artifacts")
        self.donut = load_donut_pipeline("/root/configs/donut_pipeline_v1.json", device="cuda:0",
                                         artifact_root="/artifacts")
        self.load_seconds = time.perf_counter() - start

    @modal.method()
    def environment(self):
        import platform

        import torch
        import transformers
        return {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
                "model_load_seconds": self.load_seconds}

    @modal.method()
    def extract(self, png: bytes, rectangles: dict, pixel_sha256: str) -> dict:
        import hashlib

        import cv2
        import numpy as np
        import torch
        from experiments.run_benchmark import compact

        start = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        decode_ms = (time.perf_counter() - start) * 1000
        received = hashlib.sha256(rgb.tobytes()).hexdigest()
        out = {"pixels_match": received == pixel_sha256, "decode_ms": decode_ms}
        for kind, pipeline in (("ocr", self.ocr), ("donut", self.donut)):
            torch.cuda.reset_peak_memory_stats()
            result = pipeline.extract(rgb, rectangles) if kind == "ocr" else pipeline.extract(rgb)
            out[kind] = compact(kind, result)
            out[kind]["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20
        out["handler_ms"] = (time.perf_counter() - start) * 1000
        return out


@app.local_entrypoint()
def main():
    import cv2
    import numpy as np

    from experiments.benchmark_data import load_bases, observation_plan, pixel_sha256, render
    from experiments.donut_workshop import ROOT, new_run, write_json
    from kyc_router.degradation import load_degradation_config

    records = {}
    for line in (ROOT / PHASE5_RUN / "development_records.jsonl").open():
        r = json.loads(line)
        if r["split"] == "validation":
            records[(r["observation_id"], r["pipeline"])] = r
    observations = {o["observation_id"]: o for o in map(json.loads, (ROOT / PHASE5_RUN / "observations.jsonl").open())}

    degradation = load_degradation_config(ROOT / "configs/controlled_degradations_v1.json")
    bases = {b["identity_key"]: b for b in load_bases(("validation",), read_truth=False)}
    plan = [item for key in sorted(bases) for item in observation_plan(key)]
    warm = [i for i in plan if i["family"] == "none" and i["base_source"] == "template"][:WARMUPS]
    picks = np.random.default_rng(SEED).choice(len(plan), SAMPLE_SIZE, replace=False)
    sample = [plan[i] for i in sorted(picks)]

    def payload(item):
        base = bases[item["identity_key"]]
        rgb, _ = render(base, item, degradation)
        digest = pixel_sha256(rgb)
        assert digest == observations[item["observation_id"]]["pixel_sha256"], item["observation_id"]
        ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        return png.tobytes(), base["rectangles"], digest

    run = new_run("modal_feasibility")
    worker = Worker()
    t0 = time.perf_counter()
    env = worker.environment.remote()
    env["first_call_seconds_including_cold_start"] = time.perf_counter() - t0
    print("REMOTE", env, flush=True)
    for item in warm:
        worker.extract.remote(*payload(item))

    rows = []
    for item in sample:
        png, rectangles, digest = payload(item)
        start = time.perf_counter()
        out = worker.extract.remote(png, rectangles, digest)
        round_trip_ms = (time.perf_counter() - start) * 1000
        row = {"observation_id": item["observation_id"], "png_bytes": len(png),
               "pixels_match": out["pixels_match"], "round_trip_ms": round_trip_ms,
               "handler_ms": out["handler_ms"], "decode_ms": out["decode_ms"]}
        for kind in ("ocr", "donut"):
            ref = records[(item["observation_id"], kind)]
            got = out[kind]
            row[f"{kind}_raw_match"] = got["raw_fields"] == ref["raw_fields"]
            row[f"{kind}_tokens_match"] = got["generated_token_ids"] == ref["generated_token_ids"]
            row[f"{kind}_modal_inference_ms"] = got["inference_latency_ms"]
            row[f"{kind}_phase5_inference_ms"] = ref["inference_latency_ms"]
            row[f"{kind}_peak_cuda_mib"] = got["peak_cuda_mib"]
            if not row[f"{kind}_raw_match"]:
                row[f"{kind}_diff"] = {f: [ref["raw_fields"].get(f), got["raw_fields"].get(f)]
                                       for f in ref["raw_fields"] if ref["raw_fields"].get(f) != got["raw_fields"].get(f)}
        rows.append(row)
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    def median(key):
        return float(np.median([r[key] for r in rows]))

    summary = {
        "gpu": GPU, "sample_size": len(rows), "warmups": len(warm), "phase5_run": PHASE5_RUN,
        "remote_environment": env,
        "pixels_match": sum(r["pixels_match"] for r in rows),
        **{f"{k}_raw_match": sum(r[f"{k}_raw_match"] for r in rows) for k in ("ocr", "donut")},
        **{f"{k}_tokens_match": sum(r[f"{k}_tokens_match"] for r in rows) for k in ("ocr", "donut")},
        **{f"median_{k}": median(k) for k in (
            "round_trip_ms", "handler_ms", "png_bytes", "ocr_modal_inference_ms", "ocr_phase5_inference_ms",
            "donut_modal_inference_ms", "donut_phase5_inference_ms")},
        "max_peak_cuda_mib": {k: max(r[f"{k}_peak_cuda_mib"] for r in rows) for k in ("ocr", "donut")},
    }
    write_json(run / "rows.json", rows)
    write_json(run / "summary.json", summary)
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)
    print("RUN", run.relative_to(ROOT), flush=True)
