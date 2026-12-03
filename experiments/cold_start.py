"""E7: how long does a stopped GPU node take to serve again?

    PYTHONPATH=src:. .venv/bin/python -m experiments.cold_start ocr_a vlm_a --repeats 2

For each node and repeat: deploy it alone in a throw-away Modal app
(KYC_APP=kyc-router-cold, pinned to KYC_REGION, default the `us` group), then poll its /stats from this
machine once per second until it answers, send one real card to /infer, and
stop the app. The container image is already built and cached, so this
measures scheduling a GPU, starting the container, loading weights from the
volume, and the three warm-up requests, not an image build.

Timestamps all come from this machine's clock; the worker's own load and
warm-up seconds come from its /stats ``startup`` field. Results:
outputs/serving/e7-cold/<node>-<repeat>.json.
"""

import argparse
import json
import os
import subprocess
import time

import httpx
import numpy as np

from kyc_router.serving.wire import encode
from .donut_workshop import ROOT

APP = "kyc-router-cold"
# Same placement as the main deployment (us-east had no free L4 on 2026-12-03, so the pin is the US group).
REGION = os.environ.get("KYC_REGION", "us")
OUT = ROOT / "outputs/serving/e7-cold"
RECTANGLES = {f: {"x": 10, "y": 10, "width": 100, "height": 30} for f in
              ("document_number", "surname", "given_names", "date_of_birth", "expiry_date", "nationality", "sex")}


def deploy(node: str) -> str:
    env = {**os.environ, "KYC_NODES": node, "KYC_REGION": REGION, "KYC_APP": APP, "PYTHONPATH": "src:."}
    command = ["uv", "run", "-q", "-p", "3.13", "--no-project", "--with", "modal==1.7.0",
               "modal", "deploy", "-m", "experiments.serving_workers"]
    output = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return next(word for word in output.split() if word.startswith("https://") and "modal.run" in word)


def stop():
    subprocess.run([str(ROOT / ".venv/bin/modal"), "app", "stop", APP, "-y"], capture_output=True)


def measure(node: str, token: str) -> dict:
    t0 = time.perf_counter()
    url = deploy(node)
    deployed = time.perf_counter()
    headers = {"x-kyc-token": token}
    polls, stats = 0, None
    with httpx.Client(timeout=30) as client:
        while time.perf_counter() - t0 < 900:
            polls += 1
            try:
                response = client.get(f"{url}/stats", headers=headers)
                if response.status_code == 200:
                    stats = response.json()
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        ready = time.perf_counter()
        card = encode(np.full((680, 1084, 3), 255, np.uint8), "png1")
        response = client.post(f"{url}/infer", content=card, timeout=120,
                               headers={**headers, "x-image-encoding": "png1",
                                        "x-field-rectangles": json.dumps(RECTANGLES)})
        first = time.perf_counter()
    return {"node": node, "url": url, "deploy_cli_s": deployed - t0, "first_stats_s": ready - t0,
            "polls": polls, "first_infer_status": response.status_code, "first_infer_s": first - ready,
            "worker_startup": (stats or {}).get("startup"), "worker_label": (stats or {}).get("node"),
            "measured_at": time.time()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("nodes", nargs="+")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    token = json.loads((ROOT / "outputs/serving/tokens.json").read_text())["worker_token"]
    OUT.mkdir(parents=True, exist_ok=True)
    for node in args.nodes:
        for repeat in range(args.repeats):
            stop()
            time.sleep(5)
            try:
                result = measure(node, token)
            finally:
                stop()
            (OUT / f"{node}-{repeat}.json").write_text(json.dumps(result, indent=2))
            print(json.dumps({k: result[k] for k in ("node", "deploy_cli_s", "first_stats_s", "first_infer_s",
                                                     "worker_startup", "worker_label")}))


if __name__ == "__main__":
    main()
