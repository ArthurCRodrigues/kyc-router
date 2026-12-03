"""Load generator node: replay a fixed workload against the gateway.

    python loadgen.py --gateway https://... --workload ./workload --mode closed --concurrency 8 \
        --requests 400 --warmup 20 --out results.jsonl

Only the Python standard library and httpx are needed, so it runs on any CPU node.

Two traffic models:

closed  N virtual users; each sends its next request only after the previous
        reply. Throughput adapts to the system, so overload shows up as
        lower throughput rather than unbounded queues.
open    requests arrive on a Poisson schedule at --rate per second whether or
        not earlier ones finished. Latency is measured from each request's
        *scheduled* send time, so a stalled client cannot hide waiting
        (the "coordinated omission" mistake).

Extra request headers (for example an ingress access token) are read from the
environment variable KYC_GATEWAY_HEADERS as a JSON object, so credentials never
appear on the command line or in the output file.

A third mode, ``probe``, measures the client-to-gateway hop alone: --requests
POSTs of each --probe-sizes body to the gateway's /echo, one at a time.

Every request records the client's own end-to-end time plus the gateway's
timing breakdown from the response body. Clocks are never mixed: client times
come from this machine, gateway/worker times from theirs.
"""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import httpx


EXTRA_HEADERS = json.loads(os.environ.get("KYC_GATEWAY_HEADERS", "{}"))


def load_workload(directory: Path) -> list:
    items = [json.loads(line) for line in (directory / "workload.jsonl").open()]
    for item in items:
        item["payload"] = (directory / item["file"]).read_bytes()
    return items


async def send(client, args, item, scheduled: float, index: int, phase: str) -> dict:
    started = time.perf_counter()
    record = {"index": index, "phase": phase, "observation_id": item["observation_id"],
              "request_bytes": len(item["payload"]), "encoding": item["encoding"],
              "client_encode_ms": item.get("encode_ms"), "client_queue_ms": (started - scheduled) * 1000}
    try:
        response = await client.post(
            f"{args.gateway}/extract", content=item["payload"], timeout=args.timeout,
            headers={**EXTRA_HEADERS, "x-image-encoding": item["encoding"],
                     "x-field-rectangles": item["rectangles"], "content-type": "application/octet-stream"})
        finished = time.perf_counter()
        record.update(status=response.status_code, response_bytes=len(response.content))
        if response.status_code == 200:
            record["response"] = response.json()
        else:
            record["error"] = response.text[:300]
    except Exception as error:  # timeouts and connection failures are results, not crashes
        finished = time.perf_counter()
        record.update(status=None, error=f"{type(error).__name__}: {error}"[:300])
    record["latency_ms"] = (finished - scheduled) * 1000  # from scheduled send time
    record["service_seen_ms"] = (finished - started) * 1000
    record["finished_at_s"] = finished
    return record


async def closed_loop(client, args, workload) -> list:
    counter = {"next": 0}
    total = args.warmup + args.requests
    records = []

    async def user():
        while True:
            i = counter["next"]
            if i >= total:
                return
            counter["next"] += 1
            item = workload[i % len(workload)]
            phase = "warmup" if i < args.warmup else "measured"
            records.append(await send(client, args, item, time.perf_counter(), i, phase))

    await asyncio.gather(*(user() for _ in range(args.concurrency)))
    return records


async def open_loop(client, args, workload) -> list:
    rng = random.Random(args.seed)
    total = args.warmup + args.requests
    start = time.perf_counter() + 0.5
    offsets, t = [], 0.0
    for _ in range(total):
        t += rng.expovariate(args.rate)
        offsets.append(t)
    tasks = []
    for i, offset in enumerate(offsets):
        scheduled = start + offset
        delay = scheduled - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        item = workload[i % len(workload)]
        phase = "warmup" if i < args.warmup else "measured"
        tasks.append(asyncio.create_task(send(client, args, item, scheduled, i, phase)))
    return list(await asyncio.gather(*tasks))


async def probe(client, args) -> list:
    records = []
    for size in args.probe_sizes:
        payload = b"\0" * size
        for i in range(args.warmup + args.requests):
            started = time.perf_counter()
            response = await client.post(f"{args.gateway}/echo", content=payload, headers=EXTRA_HEADERS,
                                         timeout=args.timeout)
            elapsed = (time.perf_counter() - started) * 1000
            records.append({"index": len(records), "phase": "warmup" if i < args.warmup else "measured",
                            "bytes": size, "status": response.status_code, "latency_ms": elapsed})
    return records


def reencode(workload: list, encoding: str) -> list:
    """Losslessly re-encode every payload before the run, timing the client-side encode."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kyc_router.serving.wire import decode, encode

    for item in workload:
        pixels = decode(item["payload"], item["encoding"])
        started = time.perf_counter()
        item["payload"] = encode(pixels, encoding)
        item["encode_ms"] = (time.perf_counter() - started) * 1000
        item["encoding"] = encoding
    return workload


async def main_async(args):
    if args.mode == "probe":
        async with httpx.AsyncClient() as client:
            records = await probe(client, args)
        with open(args.out, "w") as handle:
            handle.write(json.dumps({"meta": vars(args)}) + "\n")
            for r in records:
                handle.write(json.dumps(r) + "\n")
        for size in args.probe_sizes:
            lat = sorted(r["latency_ms"] for r in records
                         if r["bytes"] == size and r["phase"] == "measured" and r["status"] == 200)
            print(json.dumps({"bytes": size, "ok": len(lat), "p50": lat[len(lat) // 2] if lat else None}))
        return
    workload = load_workload(Path(args.workload))
    if args.limit:
        workload = workload[:args.limit]
    if args.reencode:
        workload = reencode(workload, args.reencode)
    if args.shuffle_seed is not None:
        random.Random(args.shuffle_seed).shuffle(workload)
    limits = httpx.Limits(max_connections=1024, max_keepalive_connections=1024)
    async with httpx.AsyncClient(limits=limits) as client:
        began = time.perf_counter()
        records = await (closed_loop if args.mode == "closed" else open_loop)(client, args, workload)
        wall = time.perf_counter() - began
    measured = [r for r in records if r["phase"] == "measured"]
    with open(args.out, "w") as handle:
        handle.write(json.dumps({"meta": {**vars(args), "wall_seconds": wall, "measured": len(measured)}}) + "\n")
        for r in sorted(records, key=lambda r: r["index"]):
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in measured if r.get("status") == 200]
    lat = sorted(r["latency_ms"] for r in ok)
    if lat:
        span = max(r["finished_at_s"] for r in measured) - min(r["finished_at_s"] for r in measured)
        print(json.dumps({"ok": len(ok), "errors": len(measured) - len(ok),
                          "p50": lat[len(lat) // 2], "p95": lat[int(0.95 * (len(lat) - 1))],
                          "p99": lat[int(0.99 * (len(lat) - 1))],
                          "throughput_rps": len(ok) / span if span > 0 else None}))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--gateway", required=True)
    p.add_argument("--workload")
    p.add_argument("--limit", type=int, default=0, help="use only the first N workload items")
    p.add_argument("--reencode", help="lossless encoding to convert payloads to before the run (needs numpy, cv2)")
    p.add_argument("--probe-sizes", type=int, nargs="+", default=[0, 1000000])
    p.add_argument("--mode", choices=("closed", "open", "probe"), default="closed")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--shuffle-seed", type=int, default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse()))
