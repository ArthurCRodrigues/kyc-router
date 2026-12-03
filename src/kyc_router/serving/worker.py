"""Worker node core: one model, one GPU, an explicit first-in-first-out queue.

A GPU runs one batch-size-one generation at a time. If requests simply raced
for it, waiting would be invisible inside "inference time". Here every request
takes a ticket, waits for the single service slot, and the worker reports how
long it waited (queue_wait_ms) separately from how long it was served
(service_ms). Both are measured on this node's clock only.
"""

import asyncio
from collections.abc import Callable
import json
import time

from .wire import timed_decode

RECTANGLES_HEADER = "x-field-rectangles"


class WorkerCore:
    def __init__(self, extract: Callable, *, kind: str, node: str, needs_rectangles: bool):
        self.extract = extract
        self.kind = kind
        self.node = node
        self.needs_rectangles = needs_rectangles
        self._slot = asyncio.Lock()  # waiters acquire in arrival order
        self.waiting = 0
        self.in_service = 0
        self.completed = 0
        self.ewma_service_ms = None
        self.startup: dict = {}  # filled by the node launcher (model load and warm-up seconds)

    def stats(self) -> dict:
        return {"node": self.node, "kind": self.kind, "waiting": self.waiting, "in_service": self.in_service,
                "completed": self.completed, "ewma_service_ms": self.ewma_service_ms, "startup": self.startup}

    async def handle(self, payload: bytes, encoding: str, rectangles_json: str | None) -> dict:
        arrived = time.perf_counter()
        image, decode_ms = await asyncio.to_thread(timed_decode, payload, encoding)
        rectangles = json.loads(rectangles_json) if self.needs_rectangles else None
        if self.needs_rectangles and not rectangles:
            raise ValueError("This pipeline needs field rectangles.")
        args = (image, rectangles) if self.needs_rectangles else (image,)
        queued = time.perf_counter()
        depth_on_arrival = self.waiting + self.in_service
        self.waiting += 1
        acquired = False
        try:
            async with self._slot:
                acquired = True
                self.waiting -= 1
                self.in_service += 1
                started = time.perf_counter()
                try:
                    result = await asyncio.to_thread(self.extract, *args)
                finally:
                    self.in_service -= 1
                finished = time.perf_counter()
        finally:
            if not acquired:  # cancelled or failed while still waiting
                self.waiting -= 1
        service_ms = (finished - started) * 1000
        self.completed += 1
        self.ewma_service_ms = service_ms if self.ewma_service_ms is None else 0.8 * self.ewma_service_ms + 0.2 * service_ms
        return {
            "node": self.node, "pipeline": self.kind,
            "raw_fields": result["raw_fields"], "fields": result["fields"],
            "semantically_valid": bool(result["validation"]["is_valid"]),
            "timing": {"decode_ms": decode_ms, "queue_wait_ms": (started - queued) * 1000,
                       "service_ms": service_ms, "inference_ms": result["inference_latency_ms"],
                       "pipeline_ms": result["latency_ms"], "handler_ms": (time.perf_counter() - arrived) * 1000},
            "queue_depth_on_arrival": depth_on_arrival,
        }


def create_worker_app(core: WorkerCore, *, token: str | None):
    """FastAPI app exposing POST /infer and GET /stats for one WorkerCore."""
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()

    def check(request: Request):
        if token and request.headers.get("x-kyc-token") != token:
            raise HTTPException(status_code=401, detail="bad token")

    @app.post("/infer")
    async def infer(request: Request):
        check(request)
        payload = await request.body()
        encoding = request.headers.get("x-image-encoding", "png1")
        try:
            return await core.handle(payload, encoding, request.headers.get(RECTANGLES_HEADER))
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.get("/stats")
    async def stats(request: Request):
        check(request)
        return core.stats()

    @app.post("/echo")
    async def echo(request: Request):
        """Network probe: receive a body and answer with its size, without touching the model."""
        check(request)
        started = time.perf_counter()
        payload = await request.body()
        return {"bytes": len(payload), "handler_ms": (time.perf_counter() - started) * 1000}

    return app
