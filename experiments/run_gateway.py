"""Start the gateway node from a settings file.

    PYTHONPATH=src python -m experiments.run_gateway gateway_settings.json --port 8080

Settings keys (see kyc_router.serving.gateway.Gateway):
    policy                 a frozen routing policy (configs/router_policies_v1.json)
    pools                  {"cheap": [worker URLs], "expensive": [worker URLs]}
    pipelines              {"cheap": "ocr", "expensive": "vlm"}
    balancer               round_robin | least_outstanding
    expensive_max_outstanding   null, or the load-aware shedding limit
    fallback_to_cheap      true/false
    timeout_s              per upstream call
    worker_token           shared token required by the workers
    admin_token            token for POST /configure
    quality_features       {"dark_threshold": 33, "bright_threshold": 229}

One uvicorn worker process: the gateway's outstanding-request counters must
live in one process to be meaningful.
"""

import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("settings")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    import uvicorn

    from kyc_router.serving.gateway import create_gateway_app

    with open(args.settings) as handle:
        settings = json.load(handle)
    uvicorn.run(create_gateway_app(settings), host=args.host, port=args.port, workers=1,
                log_level="warning", timeout_keep_alive=120)


if __name__ == "__main__":
    main()
