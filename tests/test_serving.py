import asyncio
import json
import time
import unittest

import numpy as np

from kyc_router.serving.gateway import Gateway, Pool
from kyc_router.serving.wire import ENCODINGS, decode, encode
from kyc_router.serving.worker import WorkerCore

RECTS = json.dumps({"surname": {"x": 1, "y": 1, "width": 5, "height": 5}})
FEATURE_CFG = {"dark_threshold": 33, "bright_threshold": 229}


def card(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(68, 108, 3), dtype=np.uint8)


def fake_result(valid=True):
    return {"raw_fields": {"sex": "F"}, "fields": {"sex": "F"}, "validation": {"is_valid": valid},
            "inference_latency_ms": 1.0, "latency_ms": 2.0}


class WireTest(unittest.TestCase):
    def test_every_encoding_is_lossless(self):
        image = card()
        for encoding in ENCODINGS:
            self.assertTrue(np.array_equal(decode(encode(image, encoding), encoding), image), encoding)

    def test_rejects_non_rgb_uint8(self):
        with self.assertRaises(ValueError):
            encode(np.zeros((4, 4), np.uint8), "png1")


class WorkerCoreTest(unittest.TestCase):
    def test_requests_are_served_one_at_a_time_and_waiting_is_measured(self):
        active, peak = [0], [0]

        def extract(image, rectangles):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            time.sleep(0.05)
            active[0] -= 1
            return fake_result()

        core = WorkerCore(extract, kind="ocr", node="n", needs_rectangles=True)
        payload = encode(card(), "png1")

        async def run():
            return await asyncio.gather(*(core.handle(payload, "png1", RECTS) for _ in range(4)))

        results = asyncio.run(run())
        self.assertEqual(peak[0], 1)
        waits = sorted(r["timing"]["queue_wait_ms"] for r in results)
        self.assertLess(waits[0], 25)
        self.assertGreater(waits[-1], 100)  # the last request waited for three services
        self.assertEqual(core.stats()["completed"], 4)
        self.assertEqual(core.stats()["waiting"], 0)


class FakeResponse:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status
        self.content = json.dumps(body).encode()

    def raise_for_status(self):
        if self.status_code != 200:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._body


class FakeClient:
    """Routes by URL prefix: cheap nodes answer, 'dead' nodes raise, 'slow' nodes sleep."""

    def __init__(self, cheap_valid=True):
        self.calls = []
        self.cheap_valid = cheap_valid

    async def post(self, url, content, timeout, headers):
        self.calls.append(url)
        if "dead" in url:
            raise ConnectionError("node down")
        if "slow" in url:
            await asyncio.sleep(0.05)
        kind = "ocr" if "cheap" in url else "vlm"
        return FakeResponse({"node": url, "pipeline": kind, "raw_fields": {}, "fields": {},
                             "semantically_valid": self.cheap_valid if kind == "ocr" else True,
                             "timing": {"handler_ms": 1.0}, "queue_depth_on_arrival": 0})


def settings(policy, expensive=("http://expensive-1",), **extra):
    return {"policy": policy, "pools": {"cheap": ["http://cheap-1"], "expensive": list(expensive)},
            "pipelines": {"cheap": "ocr", "expensive": "vlm"}, "quality_features": FEATURE_CFG, **extra}


class GatewayTest(unittest.TestCase):
    def handle(self, gateway):
        return asyncio.run(gateway.handle(encode(card(), "png1"), "png1", RECTS))

    def test_policy_route_and_hop_accounting(self):
        client = FakeClient()
        out = self.handle(Gateway(settings({"kind": "always", "route": "expensive"}), client=client))
        self.assertEqual((out["route"], out["pipeline"]), ("expensive", "vlm"))
        self.assertEqual(len(out["hops"]), 1)
        self.assertGreaterEqual(out["hops"][0]["upstream_ms"], 0)
        self.assertIn("sharpness", out["features"])

    def test_cascade_escalates_only_when_cheap_output_is_invalid(self):
        policy = {"kind": "cascade", "escalate_when": "cheap_output_invalid"}
        ok = self.handle(Gateway(settings(policy), client=FakeClient(cheap_valid=True)))
        bad = self.handle(Gateway(settings(policy), client=FakeClient(cheap_valid=False)))
        self.assertEqual([h["pipeline"] for h in ok["hops"]], ["ocr"])
        self.assertEqual([h["pipeline"] for h in bad["hops"]], ["ocr", "vlm"])

    def test_cascade_reports_cheap_answer_when_expensive_node_fails(self):
        policy = {"kind": "cascade", "escalate_when": "cheap_output_invalid"}
        out = self.handle(Gateway(settings(policy, expensive=("http://dead-1",)), client=FakeClient(cheap_valid=False)))
        self.assertEqual((out["route"], out["pipeline"]), ("cheap", "ocr"))
        self.assertTrue(out["events"][0].startswith("expensive_failed"))

    def test_fallback_to_cheap_when_expensive_node_fails(self):
        out = self.handle(Gateway(settings({"kind": "always", "route": "expensive"}, expensive=("http://dead-1",)),
                                  client=FakeClient()))
        self.assertEqual(out["route"], "cheap")
        self.assertTrue(out["events"][0].startswith("fallback"))

    def test_load_shedding_uses_outstanding_requests(self):
        gateway = Gateway(settings({"kind": "always", "route": "expensive"}, expensive=("http://slow-1",),
                                   expensive_max_outstanding=1), client=FakeClient())
        payload = encode(card(), "png1")

        async def run():
            return await asyncio.gather(*(gateway.handle(payload, "png1", RECTS) for _ in range(3)))

        routes = sorted(r["route"] for r in asyncio.run(run()))
        self.assertEqual(routes, ["cheap", "cheap", "expensive"])

    def test_least_outstanding_prefers_idle_node(self):
        pool = Pool("p", ["a", "b"], "least_outstanding")
        pool.outstanding["a"] = 3
        self.assertEqual(pool.pick(), "b")


class EndpointTest(unittest.TestCase):
    def test_echo_and_tokens(self):
        from fastapi.testclient import TestClient

        from kyc_router.serving.gateway import create_gateway_app
        from kyc_router.serving.worker import create_worker_app

        core = WorkerCore(lambda image: fake_result(), kind="vlm", node="w", needs_rectangles=False)
        worker = TestClient(create_worker_app(core, token="t"))
        self.assertEqual(worker.post("/echo", content=b"x" * 10).status_code, 401)
        reply = worker.post("/echo", content=b"x" * 10, headers={"x-kyc-token": "t"}).json()
        self.assertEqual(reply["bytes"], 10)
        settings = {"policy": {"kind": "always", "route": "cheap"}, "pools": {"cheap": ["http://w"], "expensive": ["http://v"]},
                    "pipelines": {"cheap": "ocr", "expensive": "vlm"}, "admin_token": "a", "quality_features": FEATURE_CFG}
        with TestClient(create_gateway_app(settings)) as gateway:
            self.assertEqual(gateway.post("/echo", content=b"abc").json(), {"bytes": 3})
            self.assertEqual(gateway.post("/probe", json={}).status_code, 401)


if __name__ == "__main__":
    unittest.main()
