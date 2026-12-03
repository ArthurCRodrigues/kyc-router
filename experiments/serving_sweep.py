"""Drive one preregistered serving experiment through serving_cluster.py (Phase 7).

    ~/.claude/skills/sandbox-providers/scripts/with_creds.py e2b -- python3 experiments/serving_sweep.py e3
    ... e4 --session e4-shedding --policy tree --rate 1.2 --workload-dir workload-validation
    ... e5 --ocr URL --vlm URL --vlm-x URL
    ... e6 --ocr URL --vlm URL --vlm-x URL --vlm-x-app kyc-router-vlmx --stop-after 60

Runs every point of an experiment in configs/serving_experiments_v1.json one
after another: for each point it reconfigures the gateway (policy, shedding
limit, balancer) and runs the load generator on the load-generator node. Points
that already have a raw file in outputs/serving/<session>/ are skipped, so an
interrupted sweep resumes where it stopped. The E2B nodes are refreshed (paused
and resumed) before each point to stay under the provider's one-hour limit.
"""

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES = json.loads((ROOT / "configs/router_policies_v1.json").read_text())["pairs"]["v2_ocr_vlm"]["policies"]
CLUSTER = [shutil.which("uv") or str(Path.home() / ".local/bin/uv"), "run", "-q", str(ROOT / "experiments/serving_cluster.py")]
E3_POLICIES = ["always_cheap", "always_expensive", "tree", "sharpness", "cascade"]


def policy(name: str) -> dict:
    return {k: v for k, v in POLICIES[name].items() if k not in ("candidate", "meets_target_on_validation")}


def cluster(*args: str) -> str:
    result = subprocess.run([*CLUSTER, *args], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{' '.join(args)} failed:\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def point(session: str, name: str, settings: dict, loadgen: list[str], workload_dir: str = "workload",
          during=None):
    """One run. ``during(started)`` runs in a thread alongside the load (E6 failure injection)."""
    if (ROOT / "outputs/serving" / session / f"{name}.meta.json").exists():
        print("skip", session, name, flush=True)
        return
    cluster("refresh")
    applied = cluster("configure", json.dumps(settings))
    started = time.time()
    side = threading.Thread(target=during, args=(started,)) if during else None
    if side:
        side.start()
    summary = cluster("load", "--settings-note", applied, "--workload-dir", workload_dir, session, name, "--",
                      *loadgen)
    if side:
        side.join()
    print(session, name, summary, flush=True)


def e3():
    for name in E3_POLICIES:
        expensive_only = name == "always_expensive"
        requests, warmup = ("30", "2") if expensive_only else ("60", "4")
        for concurrency in (1, 2, 4, 8):
            point("e3-concurrency", f"{name}-c{concurrency}",
                  {"policy": policy(name), "expensive_max_outstanding": None, "balancer": "least_outstanding"},
                  ["--mode", "closed", "--concurrency", str(concurrency), "--requests", requests,
                   "--warmup", warmup, "--timeout", "300"])


def e4(args):
    """Load shedding: open-loop Poisson at a fixed rate, one run per outstanding-request limit."""
    for limit in args.limits:
        cap = None if limit == "none" else int(limit)
        point(args.session, f"{args.policy}-limit-{limit}",
              {"policy": policy(args.policy), "expensive_max_outstanding": cap, "balancer": "least_outstanding"},
              ["--mode", "open", "--rate", str(args.rate), "--requests", "120", "--warmup", "10",
               "--timeout", "600"], workload_dir=args.workload_dir)


def e5(args):
    """Balancing across a heterogeneous VLM pool (L4 + A10G), closed loop c = 6."""
    pools = {"cheap": [args.ocr], "expensive": [args.vlm, args.vlm_x]}
    for balancer in ("round_robin", "least_outstanding"):
        point("e5-balancing", balancer,
              {"policy": policy("always_expensive"), "pools": pools, "balancer": balancer,
               "expensive_max_outstanding": None},
              ["--mode", "closed", "--concurrency", "6", "--requests", "48", "--warmup", "4", "--timeout", "600"])


def e6(args):
    """Failure: stop the vlm_x app about one third into a closed-loop c = 4 always-expensive run."""
    pools = {"cheap": [args.ocr], "expensive": [args.vlm, args.vlm_x]}
    marker = ROOT / "outputs/serving/e6-failure/stop.json"

    def stop_node(started):
        time.sleep(args.stop_after)
        stopped = time.time()
        subprocess.run([str(ROOT / ".venv/bin/modal"), "app", "stop", args.vlm_x_app, "-y"], capture_output=True)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"app": args.vlm_x_app, "load_command_started_unix": started,
                                      "stop_issued_unix": stopped, "stop_returned_unix": time.time()}))

    point("e6-failure", "least_outstanding-fallback",
          {"policy": policy("always_expensive"), "pools": pools, "balancer": "least_outstanding",
           "expensive_max_outstanding": None, "fallback_to_cheap": True},
          ["--mode", "closed", "--concurrency", "4", "--requests", "60", "--warmup", "4", "--timeout", "600"],
          during=stop_node)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="experiment", required=True)
    sub.add_parser("e3").set_defaults(f=lambda a: e3())
    p = sub.add_parser("e4")
    p.add_argument("--session", required=True)
    p.add_argument("--policy", required=True, choices=E3_POLICIES)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--limits", nargs="+", default=["none", "1", "2", "4"])
    p.add_argument("--workload-dir", default="workload")
    p.set_defaults(f=e4)
    for name, fn in (("e5", e5), ("e6", e6)):
        p = sub.add_parser(name)
        p.add_argument("--ocr", required=True)
        p.add_argument("--vlm", required=True)
        p.add_argument("--vlm-x", required=True)
        p.add_argument("--vlm-x-app", default="kyc-router-vlmx")
        p.add_argument("--stop-after", type=float, default=60.0)
        p.set_defaults(f=fn)
    args = parser.parse_args()
    args.f(args)
