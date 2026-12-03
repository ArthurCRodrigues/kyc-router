"""Phase 7: turn raw serving runs into tracked tables and figures.

    PYTHONPATH=src:. .venv/bin/python -m experiments.analyze_serving

Inputs (ignored, local): outputs/serving/<session>/<name>.jsonl + <name>.meta.json
written by experiments/serving_cluster.py, and probe files <name>.json.

Writes:
    results/serving/requests.csv   one row per measured request: route, bytes, every timed component
    results/serving/runs.csv       one row per run: percentiles, throughput, errors, routes, parity, cost
    results/serving/probes.csv     network probe medians per hop and payload size
    results/serving/cold_starts.csv  E7: deploy-to-ready and first-inference times per node and repeat
    docs/figures/phase7/*.png

Timing rules (contract 22.6): every component is a difference of two
timestamps on one machine. ``ingress_upload_ms`` is the client's end-to-end
time minus the gateway's own total, i.e. upload + E2B ingress + response
download; ``network_ms`` is the gateway's upstream time minus the worker's
handler time for the same request.

Parity: every successful response's raw fields are compared with the benchmark
record of the same observation and pipeline. Test records are read only after
the test split has been unsealed (results/test/unseal_record.json).
"""

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .donut_workshop import ROOT, read_json

SERVING = ROOT / "outputs/serving"
OUT = ROOT / "results/serving"
FIGURES = ROOT / "docs/figures/phase7"
PHASE5 = ROOT / "outputs/phase5_benchmark/20261127T113305588897Z"
PRICES = read_json(ROOT / "configs/serving_prices_v1.json")
GPU_OF_LABEL = {"Tesla T4": "T4", "NVIDIA L4": "L4", "NVIDIA A10G": "A10G", "NVIDIA A10": "A10G"}


def _records(path: Path):
    for line in path.open():
        yield json.loads(line)


def _raw(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def reference_outputs() -> dict:
    """(observation_id, pipeline) -> raw fields from the benchmark runs."""
    files = [PHASE5 / "development_records.jsonl"]
    vlm_runs = sorted(p for p in (ROOT / "outputs/vlm_benchmark").glob("*") if (p / "completion.json").exists())
    if vlm_runs:
        files.append(vlm_runs[-1] / "development_records.jsonl")
    if (ROOT / "results/test/unseal_record.json").exists():
        files.append(PHASE5 / "sealed_test/records.jsonl")
        if vlm_runs:
            files.append(vlm_runs[-1] / "sealed_test/records.jsonl")
    out = {}
    for path in files:
        for r in _records(path):
            pipeline = r.get("pipeline") or "vlm"
            out[(r["observation_id"], pipeline)] = _raw(r["raw_fields"])
    return out


def correctness_table() -> pd.DataFrame:
    """observation_id -> correct-field counts per pipeline (validation, and test once unsealed)."""
    v2 = ROOT / "results/benchmark_v2.csv"
    tables = [pd.read_csv(v2 if v2.exists() else ROOT / "results/benchmark.csv")]
    if (ROOT / "results/test/benchmark_test.csv").exists():
        tables.append(pd.read_csv(ROOT / "results/test/benchmark_test.csv"))
    table = pd.concat(tables, ignore_index=True)
    columns = [c for c in ("ocr_correct_fields", "donut_correct_fields", "vlm_correct_fields") if c in table]
    return table.set_index("observation_id")[columns]


def request_rows(session: str, name: str, meta: dict, path: Path) -> list:
    rows = []
    for r in list(_records(path))[1:]:
        if r.get("phase") != "measured":
            continue
        row = {"session": session, "run": name, "index": r["index"], "observation_id": r.get("observation_id"),
               "encoding": r.get("encoding"), "request_bytes": r.get("request_bytes"), "status": r.get("status"),
               "error": r.get("error"), "latency_ms": r["latency_ms"], "client_queue_ms": r.get("client_queue_ms"),
               "client_encode_ms": r.get("client_encode_ms"),
               "start_s": r.get("finished_at_s", 0) - r["latency_ms"] / 1000, "end_s": r.get("finished_at_s")}
        response = r.get("response")
        if response:
            gateway = response["gateway"]
            row.update(route=response["route"], policy_route=response.get("policy_route"),
                       pipeline=response["pipeline"], events=";".join(response.get("events", [])),
                       hops=len(response["hops"]), gateway_decode_ms=gateway["decode_ms"],
                       gateway_features_ms=gateway["features_ms"], gateway_total_ms=gateway["total_ms"],
                       ingress_upload_ms=r["latency_ms"] - gateway["total_ms"],
                       raw_fields=json.dumps(response.get("raw_fields"), ensure_ascii=False, sort_keys=True))
            for i, hop in enumerate(response["hops"][:2]):
                worker = hop.get("worker") or {}
                row.update({f"hop{i}_pipeline": hop.get("pipeline"), f"hop{i}_node": hop.get("node"),
                            f"hop{i}_url": hop.get("node_url"), f"hop{i}_upstream_ms": hop.get("upstream_ms"),
                            f"hop{i}_network_ms": hop.get("network_ms"),
                            f"hop{i}_queue_depth": hop.get("queue_depth_on_arrival"),
                            **{f"hop{i}_worker_{k}": v for k, v in worker.items()}})
        rows.append(row)
    return rows


def percentile(values, q):
    values = np.asarray(values, dtype=float)
    return float(np.percentile(values, q)) if len(values) else float("nan")


def gpu_map(requests: pd.DataFrame) -> dict:
    """URL -> GPU type, learned from the node labels of every served request in every run."""
    gpu_of_url = {}
    for i in (0, 1):
        if f"hop{i}_url" in requests:
            for url, node in requests[[f"hop{i}_url", f"hop{i}_node"]].dropna().itertuples(index=False):
                gpu_of_url[url] = GPU_OF_LABEL.get(node.split("@")[1], node.split("@")[1])
    return gpu_of_url


GPU_OF_URL: dict = {}  # filled by main() before any run is summarized


def node_prices(requests: pd.DataFrame, pools: dict) -> tuple[float, str]:
    """Price per second of every deployed node in the run, idle ones included (list price, no region multiplier).

    A node that served nothing in this run (the idle VLM under Always OCR) still bills, so its GPU type is
    taken from any run that used the same URL."""
    gpu_of_url = {**GPU_OF_URL, **gpu_map(requests)}
    urls = sorted({u for urls in pools.values() for u in urls})
    gpus = [gpu_of_url.get(u) for u in urls]
    price = sum(PRICES["modal_gpu_per_second"].get(g, 0.0) for g in gpus if g)
    node = PRICES["e2b_node"]
    price += 2 * (node["vcpu"] * PRICES["e2b_per_second"]["vcpu"] + node["memory_gib"] * PRICES["e2b_per_second"]["gib_memory"])
    return price, "+".join(g or "?" for g in gpus)


def deployed_pools(meta: dict, requests: pd.DataFrame) -> dict:
    """Pool -> worker URLs: the run's recorded workers plus every node observed serving it.

    The E5 meta files recorded the default worker list, not the two-node VLM pool the gateway was configured
    with; the per-request node labels are the ground truth for which nodes were deployed."""
    pools = {pool: set(urls) for pool, urls in meta.get("workers", {}).items()}
    for i in (0, 1):
        if f"hop{i}_url" in requests:
            for url, pipeline in requests[[f"hop{i}_url", f"hop{i}_pipeline"]].dropna().itertuples(index=False):
                pools.setdefault("cheap" if pipeline == "ocr" else "expensive", set()).add(url)
    return {pool: sorted(urls) for pool, urls in pools.items()}


def summarize(session: str, name: str, meta: dict, requests: pd.DataFrame, references: dict,
              correct: pd.DataFrame) -> dict:
    ok = requests[requests.status == 200]
    pools = deployed_pools(meta, requests)
    span = (requests.end_s.max() - requests.start_s.min()) if len(requests) else float("nan")
    args = meta.get("loadgen_args", [])
    option = {args[i].lstrip("-"): args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
    row = {"session": session, "run": name, "mode": option.get("mode"), "concurrency": option.get("concurrency"),
           "rate": option.get("rate"), "settings": meta.get("gateway_settings", ""),
           "requests": len(requests), "ok": len(ok), "errors": int((requests.status != 200).sum()),
           "p50_ms": percentile(ok.latency_ms, 50), "p95_ms": percentile(ok.latency_ms, 95),
           "p99_ms": percentile(ok.latency_ms, 99), "mean_ms": float(ok.latency_ms.mean()),
           "throughput_rps": len(ok) / span if span else float("nan"), "wall_s": span,
           "median_request_bytes": float(requests.request_bytes.median())}
    if len(ok):
        row.update(expensive_share=float((ok.route == "expensive").mean()),
                   shed=int(ok.events.str.contains("shed").sum()),
                   fallback=int(ok.events.str.contains("fallback|expensive_failed").sum()),
                   escalated=int((ok.hops > 1).sum()),
                   **{f"median_{c}": float(ok[c].median()) for c in (
                       "ingress_upload_ms", "gateway_decode_ms", "gateway_features_ms", "gateway_total_ms",
                       "hop0_network_ms", "hop0_worker_decode_ms", "hop0_worker_queue_wait_ms",
                       "hop0_worker_inference_ms", "hop0_worker_handler_ms") if c in ok})
        if "hop0_worker_queue_wait_ms" in ok:
            row["p95_hop0_queue_wait_ms"] = percentile(ok.hop0_worker_queue_wait_ms, 95)
        # Per pool (cheap = OCR, expensive = VLM): utilization = service time / (window x nodes), and queue wait
        # on whichever hop reached that pool (the cascade's VLM call is hop 1).
        for pool, pipeline in (("cheap", "ocr"), ("expensive", "vlm")):
            nodes = max(len(pools.get(pool, [])), 1)
            service, waits = 0.0, []
            for i in (0, 1):
                if f"hop{i}_worker_service_ms" in ok:
                    mine = ok[ok[f"hop{i}_pipeline"] == pipeline]
                    service += float(mine[f"hop{i}_worker_service_ms"].sum())
                    waits.extend(mine[f"hop{i}_worker_queue_wait_ms"].dropna().tolist())
            row[f"{pipeline}_utilization"] = service / (span * 1000 * nodes) if span else float("nan")
            row[f"{pipeline}_median_queue_wait_ms"] = percentile(waits, 50)
            row[f"{pipeline}_p95_queue_wait_ms"] = percentile(waits, 95)
        compared = identical = 0
        served_correct, scored = 0, 0
        for r in ok.itertuples():
            reference = references.get((r.observation_id, r.pipeline))
            if reference is not None:
                compared += 1
                identical += json.loads(r.raw_fields) == reference
            column = f"{r.pipeline}_correct_fields"
            if r.observation_id in correct.index and column in correct:
                served_correct += int(correct.at[r.observation_id, column])
                scored += 1
        row.update(parity_compared=compared, parity_identical=identical,
                   served_macro_field_em=served_correct / (7 * scored) if scored else float("nan"),
                   served_scored=scored)
    price, gpus = node_prices(requests, pools)
    row.update(deployment_gpus=gpus, deployment_usd_per_hour=price * 3600,
               usd_per_1000_requests=price * span / len(ok) * 1000 if len(ok) else float("nan"))
    return row


def probe_rows(session: str, name: str, data: dict) -> list:
    rows = []
    for r in data["gateway_to_worker"]:
        rows.append({"session": session, "run": name, "hop": "gateway->worker", "target": r["url"],
                     "bytes": r["bytes"], "repeat": r["repeat"], "status": r["status"],
                     "ms": r["round_trip_ms"] - (r["worker_handler_ms"] or 0.0)})
    for target, samples in data.get("curl", {}).items():
        for i, s in enumerate(samples):
            for phase in ("dns", "tcp", "tls", "first_byte", "total"):
                rows.append({"session": session, "run": name, "hop": f"curl {phase}", "target": target,
                             "bytes": 0, "repeat": i + 1, "status": 200, "ms": s[phase] * 1000})
    for r in data["client_to_gateway"]:
        rows.append({"session": session, "run": name, "hop": "client->gateway", "target": "gateway",
                     "bytes": r["bytes"], "repeat": r["index"], "status": r["status"], "ms": r["latency_ms"],
                     "warmup": r["phase"] == "warmup"})
    return rows


def figure_wire(requests: pd.DataFrame):
    data = requests[(requests.session == "e1-wire") & (requests.status == 200)]
    if data.empty:
        return
    order = ["raw", "zlib", "png1", "png3", "png9", "webp"]
    parts = [("client encode", "client_encode_ms"), ("upload + ingress", "ingress_upload_ms"),
             ("gateway decode+features", None), ("gateway->worker network", "hop0_network_ms"),
             ("worker decode", "hop0_worker_decode_ms"), ("OCR inference", "hop0_worker_inference_ms")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    bottom = np.zeros(len(order))
    for label, column in parts:
        values = []
        for e in order:
            d = data[data.run == e]
            values.append(float((d.gateway_decode_ms + d.gateway_features_ms).median()) if column is None
                          else float(d[column].median()))
        left.bar(order, values, bottom=bottom, label=label)
        bottom += np.array(values)
    left.set_ylabel("median ms per request")
    left.set_title("Where a single OCR request's time goes, by wire encoding")
    left.legend(fontsize=7)
    sizes = [data[data.run == e].request_bytes.median() / 1e6 for e in order]
    right.bar(order, sizes, color="#888")
    right.set_ylabel("median request size (MB)")
    right.set_title("Lossless payload size (same pixels)")
    fig.tight_layout()
    fig.savefig(FIGURES / "wire_encodings.png", dpi=130)
    plt.close(fig)


def figure_probes(probes: pd.DataFrame):
    if probes.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    data = probes[(probes.status == 200) & (probes.repeat > 0) & ~probes.hop.str.startswith("curl")].copy()
    if "warmup" in data:
        data = data[data.warmup != True]  # noqa: E712
    data["node"] = np.where(data.hop == "client->gateway", "gateway",
                            data.target.str.extract(r"--kyc-([a-z]+-[a-z])\.", expand=False).fillna(data.target))
    for (session, run, hop, node), d in data.groupby(["session", "run", "hop", "node"]):
        medians = d.groupby("bytes").ms.median()
        ax.plot(medians.index / 1e6, medians.values, marker="o", label=f"{session}/{run}: {hop} {node}")
    ax.set_xlabel("request body (MB)")
    ax.set_ylabel("median round trip minus server handler (ms)")
    ax.set_title("Network cost per hop versus payload size")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "network_probes.png", dpi=130)
    plt.close(fig)


def figure_concurrency(runs: pd.DataFrame):
    """E3: latency, accuracy/throughput, and VLM share versus closed-loop concurrency, one line per policy."""
    data = runs[runs.session == "e3-concurrency"].copy()
    if data.empty:
        return
    data["policy"] = data.run.str.rsplit("-c", n=1).str[0]
    data["concurrency"] = data.concurrency.astype(int)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.3))
    for policy, cell in data.sort_values("concurrency").groupby("policy"):
        axes[3].plot(cell.concurrency, 100 * cell.expensive_share, marker="o", label=policy)
        axes[0].plot(cell.concurrency, cell.p50_ms / 1000, marker="o", label=policy)
        axes[1].plot(cell.concurrency, cell.p95_ms / 1000, marker="o", label=policy)
        axes[2].plot(cell.throughput_rps, 100 * cell.served_macro_field_em, marker="o", label=policy)
    axes[0].set_title("median latency vs concurrency")
    axes[1].set_title("p95 latency vs concurrency")
    axes[2].set_title("served accuracy vs throughput (points: c = 1, 2, 4, 8)")
    for ax in axes[:2]:
        ax.set_xlabel("closed-loop concurrency")
        ax.set_ylabel("seconds")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
    axes[2].set_xlabel("throughput (requests/s)")
    axes[2].set_ylabel("served Macro Field EM (%)")
    axes[3].set_title("routing distribution vs concurrency")
    axes[3].set_xlabel("closed-loop concurrency")
    axes[3].set_ylabel("% of requests answered by the VLM")
    axes[3].set_xscale("log", base=2)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "concurrency_sweep.png", dpi=130)
    plt.close(fig)


def figure_tradeoff(runs: pd.DataFrame):
    """Served accuracy against expensive usage and p99, the Phase 7 'done when' graphs."""
    data = runs[runs.session.isin(["e3-concurrency", "e4-shedding-test"])].copy()
    if data.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    data["series"] = np.where(data.session == "e3-concurrency", data.run.str.rsplit("-c", n=1).str[0],
                              data.session + ": " + data.run)
    for series, cell in data.groupby("series"):
        axes[0].scatter(100 * cell.expensive_share, 100 * cell.served_macro_field_em, label=series)
        axes[1].scatter(cell.p99_ms / 1000, 100 * cell.served_macro_field_em, label=series)
        for r in cell.itertuples():
            if r.session == "e3-concurrency":
                axes[1].annotate(f"c{int(r.concurrency)}", (r.p99_ms / 1000, 100 * r.served_macro_field_em),
                                 fontsize=6, xytext=(2, 3), textcoords="offset points")
    axes[0].set_xlabel("% of served requests answered by the VLM")
    axes[1].set_xlabel("p99 latency (s)")
    axes[1].set_xscale("log")
    for ax in axes:
        ax.set_ylabel("served Macro Field EM (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "served_tradeoffs.png", dpi=130)
    plt.close(fig)


def figure_timeline(requests: pd.DataFrame, session: str, name: str):
    """Per-request latency over time, coloured by route/events (E4 shedding, E6 failure)."""
    data = requests[(requests.session == session)]
    if data.empty:
        return
    runs = sorted(data.run.unique())
    fig, axes = plt.subplots(len(runs), 1, figsize=(10, 2.4 * len(runs)), sharex=False, squeeze=False)
    for ax, run in zip(axes[:, 0], runs):
        cell = data[data.run == run]
        t0 = cell.start_s.min()
        for label, mask, color in (
                ("ocr", (cell.pipeline == "ocr") & ~cell.events.fillna("").str.contains("shed|fallback|expensive_failed"), "#1f77b4"),
                ("vlm", cell.pipeline == "vlm", "#9467bd"),
                ("shed/fallback to ocr", cell.events.fillna("").str.contains("shed|fallback|expensive_failed"), "#ff7f0e"),
                ("error", cell.status != 200, "#d62728")):
            part = cell[mask]
            ax.scatter(part.start_s - t0, part.latency_ms / 1000, s=8, color=color, label=label)
        ax.set_title(run, fontsize=9)
        ax.set_ylabel("latency (s)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=4)
    axes[-1, 0].set_xlabel("seconds since the first measured request was scheduled")
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    references, correct = reference_outputs(), correctness_table()
    all_requests, runs, probes, loaded = [], [], [], []
    for session_dir in sorted(p for p in SERVING.iterdir() if p.is_dir()):
        session = session_dir.name
        for path in sorted(session_dir.glob("*.jsonl")):
            meta = json.loads(path.with_suffix(".meta.json").read_text()) if path.with_suffix(".meta.json").exists() \
                else {}
            rows = pd.DataFrame(request_rows(session, path.stem, meta, path))
            if not rows.empty:
                loaded.append((session, path.stem, meta, rows))
                all_requests.append(rows)
    GPU_OF_URL.update(gpu_map(pd.concat(all_requests, ignore_index=True)))
    for session, name, meta, rows in loaded:
        runs.append(summarize(session, name, meta, rows, references, correct))
    for session_dir in sorted(p for p in SERVING.iterdir() if p.is_dir()):
        session = session_dir.name
        for path in sorted(session_dir.glob("*.json")):
            data = json.loads(path.read_text())
            if path.name.endswith(".meta.json") or "gateway_to_worker" not in data:
                continue  # run metadata, worker stats, and cold-start records are not probes
            probes.extend(probe_rows(session, path.stem, data))
    requests = pd.concat(all_requests, ignore_index=True)
    requests.drop(columns=["raw_fields"]).to_csv(OUT / "requests.csv", index=False)
    pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
    probes = pd.DataFrame(probes)
    if not probes.empty:
        keep = (probes.status == 200) & (probes.repeat > 0)
        if "warmup" in probes:
            keep &= probes.warmup != True  # noqa: E712
        summary = (probes[keep]
                   .groupby(["session", "run", "hop", "target", "bytes"]).ms
                   .agg(["count", "median", "min", "max"]).reset_index())
        summary.to_csv(OUT / "probes.csv", index=False)
    runs = pd.DataFrame(runs)
    cold = [json.loads(p.read_text()) for p in sorted((SERVING / "e7-cold").glob("*.json"))] \
        if (SERVING / "e7-cold").exists() else []
    if cold:
        pd.DataFrame([{"node": c["node"], "worker_label": c["worker_label"], "deploy_cli_s": c["deploy_cli_s"],
                       "first_stats_s": c["first_stats_s"], "first_infer_s": c["first_infer_s"],
                       "first_infer_status": c["first_infer_status"],
                       **{f"worker_{k}": v for k, v in (c["worker_startup"] or {}).items()}}
                      for c in cold]).to_csv(OUT / "cold_starts.csv", index=False)
    figure_wire(requests)
    figure_probes(probes)
    figure_concurrency(runs)
    figure_tradeoff(runs)
    figure_timeline(requests, "e4-shedding-test", "shedding_timeline.png")
    figure_timeline(requests, "e6-failure", "failure_timeline.png")
    print(pd.DataFrame(runs)[["session", "run", "ok", "errors", "p50_ms", "p95_ms", "throughput_rps",
                              "parity_compared", "parity_identical"]].to_string())


if __name__ == "__main__":
    main()
