"""Gateway node: observe the image, route it, forward it, and account for every millisecond.

Request path (all times on the gateway's own clock):

    receive bytes -> decode -> quality features -> policy decision
        -> pick a node in the chosen pool -> forward the *original bytes*
        -> (cascade only) inspect cheap output validity -> maybe forward again

Each upstream call's duration minus the worker's own handler time is the
network-plus-serialization cost of that hop; no cross-machine clock is ever
subtracted (contract 22.6).

Load awareness is deliberately simple: the gateway counts its own outstanding
requests per pool. If the policy picks the expensive pool while that pool
already has ``expensive_max_outstanding`` requests in flight, the request is
sent to the cheap pool instead ("shed"). Because the gateway is the only
client of its workers, its counts equal the workers' queue lengths without any
extra network round trip.
"""

from collections.abc import Mapping
import asyncio
import itertools
import time

from ..quality import quality_features
from ..routing import is_cascade, route, validate_policy
from .wire import timed_decode
from .worker import RECTANGLES_HEADER


class Pool:
    """A named set of interchangeable worker nodes plus a balancing rule."""

    def __init__(self, name: str, urls: list[str], balancer: str):
        if not urls:
            raise ValueError(f"Pool {name} has no nodes.")
        if balancer not in ("round_robin", "least_outstanding"):
            raise ValueError(f"Unknown balancer: {balancer}")
        self.name, self.urls, self.balancer = name, list(urls), balancer
        self.outstanding = {u: 0 for u in self.urls}
        self._cycle = itertools.cycle(self.urls)

    def total_outstanding(self) -> int:
        return sum(self.outstanding.values())

    def pick(self) -> str:
        if self.balancer == "round_robin":
            return next(self._cycle)
        low = min(self.outstanding.values())
        # Ties rotate through the cycle so equal nodes share work.
        for _ in range(len(self.urls)):
            url = next(self._cycle)
            if self.outstanding[url] == low:
                return url
        return self.urls[0]


class Gateway:
    def __init__(self, settings: Mapping, *, client):
        policy = settings["policy"]
        validate_policy(policy)
        self.policy = policy
        self.settings = dict(settings)
        self.pools = {r: Pool(r, settings["pools"][r], settings.get("balancer", "least_outstanding"))
                      for r in ("cheap", "expensive")}
        self.pipeline_of = dict(settings["pipelines"])  # route -> pipeline name, e.g. cheap -> ocr
        self.client = client
        self.timeout_s = float(settings.get("timeout_s", 60))
        self.max_outstanding = settings.get("expensive_max_outstanding")
        self.fallback = bool(settings.get("fallback_to_cheap", True))
        self.token = settings.get("worker_token")
        self.features_cfg = settings["quality_features"]

    async def _call(self, route_name: str, payload: bytes, encoding: str, rectangles: str) -> dict:
        pool = self.pools[route_name]
        url = pool.pick()
        pool.outstanding[url] += 1
        start = time.perf_counter()
        try:
            response = await self.client.post(
                f"{url}/infer", content=payload, timeout=self.timeout_s,
                headers={"x-image-encoding": encoding, RECTANGLES_HEADER: rectangles,
                         "x-kyc-token": self.token or "", "content-type": "application/octet-stream"})
            upstream_ms = (time.perf_counter() - start) * 1000
            response.raise_for_status()
            body = response.json()
        finally:
            pool.outstanding[url] -= 1
        body["hop"] = {"route": route_name, "node_url": url, "upstream_ms": upstream_ms,
                       "network_ms": upstream_ms - body["timing"]["handler_ms"],
                       "request_bytes": len(payload), "response_bytes": len(response.content)}
        return body

    async def handle(self, payload: bytes, encoding: str, rectangles: str) -> dict:
        received = time.perf_counter()
        image, decode_ms = await asyncio.to_thread(timed_decode, payload, encoding)
        start = time.perf_counter()
        features = quality_features(image, dark_threshold=self.features_cfg["dark_threshold"],
                                    bright_threshold=self.features_cfg["bright_threshold"])
        features_ms = (time.perf_counter() - start) * 1000
        del image
        hops, events = [], []
        if is_cascade(self.policy):
            policy_route = "cascade"
            first = await self._call("cheap", payload, encoding, rectangles)
            hops.append(first)
            decided = route(self.policy, features, cheap_output_valid=first["semantically_valid"])
            if decided == "expensive":
                try:
                    hops.append(await self._call("expensive", payload, encoding, rectangles))
                except Exception as error:  # keep the cheap answer, and say so
                    events.append(f"expensive_failed:{type(error).__name__}")
                    decided = "cheap"
        else:
            policy_route = route(self.policy, features)
            decided = policy_route
            if (decided == "expensive" and self.max_outstanding is not None
                    and self.pools["expensive"].total_outstanding() >= self.max_outstanding):
                decided = "cheap"
                events.append("shed_to_cheap")
            try:
                hops.append(await self._call(decided, payload, encoding, rectangles))
            except Exception as error:
                if decided == "expensive" and self.fallback:
                    events.append(f"fallback:{type(error).__name__}")
                    decided = "cheap"
                    hops.append(await self._call("cheap", payload, encoding, rectangles))
                else:
                    raise
        final = hops[-1]
        return {
            "fields": final["fields"], "raw_fields": final["raw_fields"],
            "route": decided, "pipeline": self.pipeline_of[decided], "policy_route": policy_route,
            "events": events, "features": features,
            "gateway": {"decode_ms": decode_ms, "features_ms": features_ms,
                        "total_ms": (time.perf_counter() - received) * 1000},
            "hops": [{**h["hop"], "pipeline": h["pipeline"], "node": h["node"], "worker": h["timing"],
                      "queue_depth_on_arrival": h["queue_depth_on_arrival"]} for h in hops],
        }

    def stats(self) -> dict:
        return {name: {"outstanding": pool.outstanding} for name, pool in self.pools.items()}


def create_gateway_app(settings: Mapping):
    import httpx
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
    state = {}

    @app.on_event("startup")
    async def startup():
        state["client"] = httpx.AsyncClient(limits=limits, http2=False)
        state["gateway"] = Gateway(settings, client=state["client"])

    @app.on_event("shutdown")
    async def shutdown():
        await state["client"].aclose()

    @app.post("/extract")
    async def extract(request: Request):
        payload = await request.body()
        try:
            return await state["gateway"].handle(payload, request.headers.get("x-image-encoding", "png1"),
                                                 request.headers.get(RECTANGLES_HEADER, ""))
        except Exception as error:
            raise HTTPException(status_code=502, detail=f"{type(error).__name__}: {error}")

    @app.get("/stats")
    async def stats():
        return state["gateway"].stats()

    @app.post("/echo")
    async def echo(request: Request):
        """Network probe for the client hop: answer with the body size, no work."""
        payload = await request.body()
        return {"bytes": len(payload)}

    @app.post("/probe")
    async def probe(request: Request):
        """Measure this node's hop to every worker: idle round trips and payload uploads.

        Body: {"repeats": 20, "sizes": [0, 1000000], "gap_s": 0}. Uses the same
        keep-alive client as real traffic. Repeat 0 per worker may include
        connection set-up, so it is recorded and can be separated in analysis.
        ``gap_s`` idles between calls, as real traffic does between requests, so
        idle-connection effects (for example TCP slow-start restart) become visible.
        """
        if not settings.get("admin_token") or request.headers.get("x-kyc-admin") != settings["admin_token"]:
            raise HTTPException(status_code=401, detail="bad admin token")
        body = await request.json()
        gateway = state["gateway"]
        headers = {"x-kyc-token": gateway.token or ""}
        rows = []
        for route_name, pool in gateway.pools.items():
            for url in pool.urls:
                for size in body.get("sizes", [0]):
                    payload = b"\0" * int(size)
                    for repeat in range(int(body.get("repeats", 20))):
                        if repeat and body.get("gap_s"):
                            await asyncio.sleep(float(body["gap_s"]))
                        row = {"route": route_name, "url": url, "bytes": int(size), "repeat": repeat,
                               "gap_s": float(body.get("gap_s", 0))}
                        started = time.perf_counter()
                        try:
                            response = await state["client"].post(f"{url}/echo", content=payload,
                                                                  headers=headers, timeout=60)
                        except Exception as error:  # an unreachable node is a result, not a crash
                            rows.append({**row, "status": None, "error": type(error).__name__,
                                         "round_trip_ms": (time.perf_counter() - started) * 1000,
                                         "worker_handler_ms": None})
                            continue
                        elapsed = (time.perf_counter() - started) * 1000
                        ok = response.status_code == 200
                        rows.append({**row, "status": response.status_code, "error": None, "round_trip_ms": elapsed,
                                     "worker_handler_ms": response.json()["handler_ms"] if ok else None})
        return {"rows": rows}

    @app.post("/configure")
    async def configure(request: Request):
        """Swap policy/limits between experiment runs without restarting the node."""
        if not settings.get("admin_token") or request.headers.get("x-kyc-admin") != settings["admin_token"]:
            raise HTTPException(status_code=401, detail="bad admin token")
        update = await request.json()
        merged = {**state["gateway"].settings, **update}
        state["gateway"] = Gateway(merged, client=state["client"])
        return {"policy": merged["policy"], "expensive_max_outstanding": merged.get("expensive_max_outstanding"),
                "balancer": merged.get("balancer")}

    return app
