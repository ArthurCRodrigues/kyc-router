"""Run both frozen pipelines on every Phase 5 benchmark observation.

    PYTHONPATH=src .venv/bin/python -m experiments.run_benchmark

This step is inference only. It never scores: development records are scored
later by experiments.build_benchmark, while test records are sealed. The script
loads no test reference strings and prints no accuracy.

Writes outputs/phase5_benchmark/<run>/:
    observations.jsonl            rendering metadata, pixel hash, quality features
    development_records.jsonl     train + validation pipeline outputs
    sealed_test/records.jsonl     test pipeline outputs (do not open; see SEALED.json)
"""

import gc
import json

import numpy as np
import torch

from kyc_router.degradation import load_degradation_config
from kyc_router.donut import load_donut_pipeline
from kyc_router.ocr import load_pipeline
from kyc_router.quality import load_feature_config, timed_quality_features
from .benchmark_data import load_bases, observation_plan, pixel_sha256, render
from .donut_workshop import ROOT, environment, memory, new_run, read_json, setup, sha, write_json

SOURCES = [
    "experiments/run_benchmark.py", "experiments/benchmark_data.py", "experiments/donut_workshop.py",
    "src/kyc_router/canonical.py", "src/kyc_router/degradation.py", "src/kyc_router/quality.py",
    "src/kyc_router/ocr.py", "src/kyc_router/donut.py", "src/kyc_router/serialization.py",
    "src/kyc_router/geometry.py", "src/kyc_router/normalization.py", "src/kyc_router/validation.py",
    "configs/benchmark_v1.json", "configs/quality_features_v1.json", "configs/controlled_degradations_v1.json",
    "configs/ocr_pipeline_v1.json", "configs/donut_pipeline_v1.json", "splits/alb_id_v1.csv",
]


def compact(kind, result):
    """Keep what scoring, routing, and audits need; drop large crop details."""
    record = {"raw_fields": result["raw_fields"], "fields": result["fields"],
              "validation": result["validation"],
              "inference_latency_ms": result["inference_latency_ms"],
              "end_to_end_latency_ms": result["latency_ms"]}
    if kind == "ocr":
        record["generated_token_ids"] = {f: d["generated_token_ids"] for f, d in result["field_details"].items()}
        record["generated_tokens"] = sum(len(t) for t in record["generated_token_ids"].values())
    else:
        record.update(generated_token_ids=result["generated_token_ids"], raw_sequence=result["raw_sequence"],
                      structural_failure=result["parse"]["structural_failure"],
                      eos_emitted=result["eos_emitted"],
                      length_limit_reached_without_eos=result["length_limit_reached_without_eos"],
                      generated_tokens=len(result["generated_token_ids"]))
    return record


def main():
    policy_path = ROOT / "configs/benchmark_v1.json"
    policy = read_json(policy_path)
    setup(policy["seed"])
    run = new_run("phase5_benchmark")
    write_json(run / "policy.json", policy)
    write_json(run / "environment.json", environment())
    write_json(run / "source_hashes.json", {p: sha(ROOT / p) for p in SOURCES})
    for name in SOURCES:
        target = run / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    print("RUN", run.relative_to(ROOT), flush=True)

    degradation = load_degradation_config(ROOT / policy["degradation_configuration"])
    feature_config = load_feature_config(ROOT / policy["quality_feature_configuration"])
    # Test references are never read; geometry rectangles do not include values.
    bases = {b["identity_key"]: b for b in load_bases(("train", "validation", "test"), read_truth=False)}
    assert len(bases) == 100
    items = [item for key in sorted(bases) for item in observation_plan(key)]
    assert len(items) == 2700 and len({i["observation_id"] for i in items}) == 2700

    with (run / "observations.jsonl").open("w") as handle:
        for item in items:
            base = bases[item["identity_key"]]
            image, meta = render(base, item, degradation)
            features, feature_ms = timed_quality_features(image, feature_config)
            item.update(split=base["split"], sample_id=base["sample_id"], pixel_sha256=pixel_sha256(image),
                        capture_device=base["capture_device"] if item["base_source"] == "photo" else None,
                        capture_condition=base["capture_condition"] if item["base_source"] == "photo" else None,
                        **meta, **features, feature_latency_ms=feature_ms)
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("OBSERVATIONS", len(items), flush=True)

    order = np.random.default_rng(policy["seed"]).permutation(len(items)).tolist()
    warmup = [i for i in items if bases[i["identity_key"]]["split"] == "train" and i["family"] == "none"]
    warmup = ([i for i in warmup if i["base_source"] == "template"][:policy["warmup_observations_per_base_source"]]
              + [i for i in warmup if i["base_source"] == "photo"][:policy["warmup_observations_per_base_source"]])
    sealed = run / "sealed_test"
    sealed.mkdir()
    blocks = []
    dev_handle = (run / "development_records.jsonl").open("w")
    test_handle = (sealed / "records.jsonl").open("w")
    for kind in policy["pipeline_order"]:
        manifest = ROOT / policy["pipelines"][kind]
        # Resolve through checkpoints/ so a linked artifact directory stays inside the root.
        artifacts = (ROOT / "checkpoints").resolve().parent
        pipeline = (load_pipeline(manifest, device=policy["device"], artifact_root=artifacts) if kind == "ocr"
                    else load_donut_pipeline(manifest, device=policy["device"], artifact_root=artifacts))

        def extract(item):
            base = bases[item["identity_key"]]
            image, _ = render(base, item, degradation)
            return (pipeline.extract(image, base["rectangles"]) if kind == "ocr" else pipeline.extract(image))

        for item in warmup:
            extract(item)
        torch.cuda.reset_peak_memory_stats()
        for position, index in enumerate(order):
            item = items[index]
            result = compact(kind, extract(item))
            row = {"observation_id": item["observation_id"], "identity_key": item["identity_key"],
                   "split": item["split"], "pipeline": kind, "run_position": position, **result}
            handle = test_handle if item["split"] == "test" else dev_handle
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (position + 1) % 300 == 0:
                print("PROGRESS", kind, position + 1, "/", len(order), flush=True)
        blocks.append({"pipeline": kind, "requests": len(order), "memory": memory()})
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
        write_json(run / "blocks.json", blocks)
    dev_handle.close()
    test_handle.close()
    write_json(sealed / "SEALED.json", {
        "records_sha256": sha(sealed / "records.jsonl"),
        "observations": sum(1 for i in items if i["split"] == "test"),
        "rows": 2 * sum(1 for i in items if i["split"] == "test"),
        "references_read": False, "scored": False,
        "unseal_condition": policy["sealing"]["unseal_condition"],
    })
    write_json(run / "completion.json", {
        "status": "completed", "observations": len(items), "pipeline_requests": 2 * len(items),
        "development_records_sha256": sha(run / "development_records.jsonl"),
        "observations_sha256": sha(run / "observations.jsonl"),
        "sealed_test_records_sha256": sha(sealed / "records.jsonl"),
        "policy_sha256": sha(policy_path), "test_scored": False,
    })
    print("COMPLETED", run.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
