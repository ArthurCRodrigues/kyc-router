"""Build the data behind the class demo in ``demo/`` from recorded evidence only.

    PYTHONPATH=src:. .venv/bin/python -m experiments.build_demo

The demo replays real requests; nothing on screen is simulated:

- two single-card walkthroughs, taken from the E3 ``cascade-c1`` run
  (one user, so the timings carry no queueing): every timing comes from
  ``results/serving/requests.csv``; OCR and VLM readings come from the test
  benchmark (``results/test/benchmark_test.csv``), whose outputs the served
  workers reproduced exactly (parity, docs/experiments/distributed-serving.md);
  the format check is the frozen validator run on the OCR reading, as the gateway did;
- the race: every request of the E3 ``cascade-c8`` and ``always_expensive-c8``
  runs, with start time, queue wait and inference per hop;
- headline numbers from ``results/serving/runs.csv``.

Card pixels are re-rendered from the MIDV-2020 bases with the unchanged
Phase 5 code (needs ``data/raw``). No answer-key value is read: correctness
comes from the per-field exact-match flags already in the benchmark.
"""

import json

import cv2
import pandas as pd

from kyc_router.degradation import load_degradation_config
from kyc_router.normalization import normalize_document_values
from kyc_router.schema import REQUIRED_FIELDS
from kyc_router.validation import validate_document_values

from .benchmark_data import ROOT, load_bases, observation_plan, render

OUT = ROOT / "demo"
CARDS = {  # scene key -> observation id (chosen from cascade-c1, see docs/guides/class-demo.md)
    "escalated": "alb_id/13/template/overexposure/5",
    "direct": "alb_id/76/photo/none/0",
}
RACE = {"router": "cascade-c8", "vlm": "always_expensive-c8"}


def card_scene(key, observation_id, requests, bench, bases, degradation) -> dict:
    row = requests[(requests.run == "cascade-c1") & (requests.observation_id == observation_id)].iloc[0]
    bench_row = bench.loc[observation_id]
    identity = observation_id.rsplit("/", 3)[0]
    item = next(i for i in observation_plan(identity) if i["observation_id"] == observation_id)
    base = bases[identity]
    image, meta = render(base, item, degradation)
    cv2.imwrite(str(OUT / "cards" / f"{key}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])

    ocr = json.loads(bench_row.ocr_raw_prediction)
    check = validate_document_values(normalize_document_values(ocr))
    escalated = not check["is_valid"]
    assert escalated == (row.hops == 2), "the recorded route must match the validator"
    vlm = json.loads(bench_row.vlm_raw_prediction) if escalated else None
    fields = []
    for name in REQUIRED_FIELDS:
        errors = check["field_validations"][name]["errors"]
        fields.append({
            "name": name, "box": base["rectangles"][name],
            "ocr": ocr.get(name), "ocr_ok": bool(bench_row[f"ocr_em_{name}"]),
            "check": "pass" if not errors else errors[0],  # validator code; the page words it per language
            "vlm": vlm.get(name) if vlm else None,
            "vlm_ok": bool(bench_row[f"vlm_em_{name}"]) if vlm else None,
        })
    hops = []
    for h in ("hop0", "hop1")[: int(row.hops)]:
        hops.append({
            "pipeline": row[f"{h}_pipeline"], "node": row[f"{h}_node"],
            "upstream_ms": row[f"{h}_upstream_ms"], "network_ms": row[f"{h}_network_ms"],
            "inference_ms": row[f"{h}_worker_inference_ms"], "handler_ms": row[f"{h}_worker_handler_ms"],
        })
    gateway_other = row.gateway_total_ms - row.gateway_decode_ms - row.gateway_features_ms - sum(
        h["upstream_ms"] for h in hops)
    return {
        "observation_id": observation_id,
        "source": "phone photo" if item["base_source"] == "photo" else "scanned template",
        "degradation": None if item["family"] == "none" else {"family": item["family"], "severity": item["severity"]},
        "capture": base["capture_device"] if item["base_source"] == "photo" else None,
        "fields": fields, "escalated": escalated,
        "final_correct": int(bench_row.vlm_correct_fields if escalated else bench_row.ocr_correct_fields),
        "timing": {
            "upload_ms": row.ingress_upload_ms,
            "gateway_ms": row.gateway_decode_ms + row.gateway_features_ms,
            "gateway_other_ms": gateway_other, "hops": hops,
            "return_ms": row.latency_ms - row.ingress_upload_ms - row.gateway_total_ms,
            "total_ms": row.latency_ms,
        },
        "request_bytes": int(row.request_bytes),
    }


def race_lane(run: str, requests) -> dict:
    rows = requests[(requests.session == "e3-concurrency") & (requests.run == run)].sort_values("start_s")
    t0 = rows.start_s.min()
    lanes_end, out = [], []
    for row in rows.itertuples():
        start, end = row.start_s - t0, row.end_s - t0
        # Closed loop: each of the 8 users sends its next card when the last answer returns.
        free = [i for i, e in enumerate(lanes_end) if e <= start + 0.05]
        lane = min(free, key=lambda i: start - lanes_end[i]) if free else len(lanes_end)
        if lane == len(lanes_end):
            lanes_end.append(end)
        lanes_end[lane] = end
        hops = []
        for h in ("hop0", "hop1"):
            pipeline = getattr(row, f"{h}_pipeline")
            if isinstance(pipeline, str):
                hops.append({"pipeline": pipeline, "queue_ms": getattr(row, f"{h}_worker_queue_wait_ms"),
                             "inference_ms": getattr(row, f"{h}_worker_inference_ms")})
        out.append({"lane": lane, "start_s": round(start, 3), "end_s": round(end, 3), "hops": hops,
                    "latency_ms": row.latency_ms})
    assert len(lanes_end) == 8, f"{run}: expected 8 users, found {len(lanes_end)}"
    return {"run": run, "requests": out}


def main() -> None:
    (OUT / "cards").mkdir(parents=True, exist_ok=True)
    requests = pd.read_csv(ROOT / "results/serving/requests.csv")
    runs = pd.read_csv(ROOT / "results/serving/runs.csv").set_index("run")
    bench = pd.read_csv(ROOT / "results/test/benchmark_test.csv").set_index("observation_id")
    degradation = load_degradation_config(ROOT / "configs/controlled_degradations_v1.json")
    bases = {b["identity_key"]: b for b in load_bases(("test",), read_truth=False)}

    scenes = {k: card_scene(k, o, requests[requests.session == "e3-concurrency"], bench, bases, degradation)
              for k, o in CARDS.items()}
    race = {}
    for key, run in RACE.items():
        r = runs[(runs.session == "e3-concurrency")].loc[run]
        race[key] = {**race_lane(run, requests), "summary": {
            "requests": int(r.requests), "wall_s": r.wall_s, "p99_ms": r.p99_ms, "p50_ms": r.p50_ms,
            "throughput_rps": r.throughput_rps, "usd_per_1000": r.usd_per_1000_requests,
            "vlm_share": r.expensive_share, "served_field_em": r.served_macro_field_em}}
    final = pd.read_csv(ROOT / "results/final/main_comparison.csv")
    data = {"cards": scenes, "race": race,
            "accuracy_rows": final.to_dict(orient="records"),
            "source": "experiments/build_demo.py"}
    (OUT / "data.js").write_text("// Generated by experiments/build_demo.py. Do not edit by hand.\n"
                                 f"window.DEMO = {json.dumps(data, indent=1, default=float)};\n")
    print(f"wrote {OUT / 'data.js'} and {len(scenes)} card images")


if __name__ == "__main__":
    main()
