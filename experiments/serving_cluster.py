# /// script
# requires-python = ">=3.12"
# dependencies = ["e2b==2.66.0", "httpx==0.29.0"]
# ///
"""Control the CPU side of the distributed deployment: a gateway node and a load-generator node on E2B.

Run from the repository root with E2B_API_KEY in the environment (never printed):

    uv run experiments/serving_cluster.py template                  # build the node image once (~2 min)
    uv run experiments/serving_cluster.py up --workers outputs/serving/workers.json
    uv run experiments/serving_cluster.py configure '{"policy": {...}, "balancer": "round_robin"}'
    uv run experiments/serving_cluster.py probe SESSION NAME        # network hops, no inference
    uv run experiments/serving_cluster.py load SESSION NAME -- --mode closed --concurrency 4 --requests 200
    uv run experiments/serving_cluster.py refresh                   # pause/resume: resets E2B's 1 h runtime cap
    uv run experiments/serving_cluster.py down

Topology (contract 22.6):

    load-generator node (E2B) --HTTPS ingress--> gateway node (E2B) --HTTPS--> GPU workers (Modal)

The GPU workers are deployed separately by experiments/serving_workers.py. The
workload is fetched by the load-generator node straight from the Modal data
volume (experiments/build_workload.py), not pushed from this machine.

Credentials flow only between this process and the nodes, as environment
variables or files written by the SDK: the worker token and admin token come
from outputs/serving/tokens.json, the gateway's ingress token from the E2B
SDK. Nothing secret is printed or written into results.

Results land in outputs/serving/<SESSION>/<NAME>.jsonl (+ .meta.json).
"""

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

import httpx
from e2b import CommandExitException, Sandbox, Template

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "outputs/serving/cluster.json"
TOKENS = ROOT / "outputs/serving/tokens.json"
TEMPLATE = "cc-kyc-node"
TAG = {"created-by": "claude-sandbox-skill"}

NODE_FILES = [
    "src/kyc_router/__init__.py", "src/kyc_router/geometry.py", "src/kyc_router/quality.py",
    "src/kyc_router/routing.py", "src/kyc_router/schema.py", "src/kyc_router/serving/__init__.py",
    "src/kyc_router/serving/gateway.py", "src/kyc_router/serving/wire.py", "src/kyc_router/serving/worker.py",
    "experiments/run_gateway.py", "experiments/loadgen.py", "configs/quality_features_v1.json",
]
PY = "/usr/local/bin/python"
HOME = "/home/user"
CPU, MEMORY_MB = 4, 4096


def tokens() -> dict:
    return json.loads(TOKENS.read_text())


def state() -> dict:
    return json.loads(STATE.read_text())


def code_tarball() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in NODE_FILES:
            arcname = name.removeprefix("src/")
            tar.add(ROOT / name, arcname=f"kyc/{arcname}")
    return buffer.getvalue()


def run(sb, command: str, timeout: int = 120) -> str:
    try:
        return sb.commands.run(command, timeout=timeout).stdout
    except CommandExitException as error:
        raise SystemExit(f"command failed ({error.exit_code}): {command}\n{error.stdout}\n{error.stderr}")


def cmd_template(args):
    template = (Template().from_python_image("3.13")
                .pip_install(["numpy==2.5.3", "opencv-python-headless==5.0.0.93", "pandas==3.0.5",
                              "fastapi==0.165.0", "uvicorn==0.55.0", "httpx==0.29.0"]))
    info = Template.build(template, TEMPLATE, cpu_count=CPU, memory_mb=MEMORY_MB)
    print("built", TEMPLATE, info)


def create(name: str, envs: dict | None = None) -> Sandbox:
    started = time.perf_counter()
    sb = Sandbox.create(TEMPLATE, timeout=3600, metadata={**TAG, "name": name}, envs=envs or {})
    print(name, sb.sandbox_id, f"created in {time.perf_counter() - started:.1f} s")
    sb.files.write(f"{HOME}/code.tgz", code_tarball())
    run(sb, f"cd {HOME} && tar xzf code.tgz")
    return sb


def cmd_up(args):
    secret = tokens()
    workers = json.loads(Path(args.workers).read_text())
    base = json.loads(Path(args.settings).read_text()) if args.settings else {}
    features = json.loads((ROOT / "configs/quality_features_v1.json").read_text())
    settings = {"policy": {"kind": "always", "route": "cheap"}, "pipelines": {"cheap": "ocr", "expensive": "vlm"},
                "balancer": "least_outstanding", "expensive_max_outstanding": None, "fallback_to_cheap": True,
                "timeout_s": 300, **base, "pools": workers["pools"],
                "quality_features": {k: features[k] for k in ("dark_threshold", "bright_threshold")},
                "worker_token": secret["worker_token"], "admin_token": secret["admin_token"]}
    gateway = create("cc-kyc-gateway")
    gateway.files.write(f"{HOME}/settings.json", json.dumps(settings))
    gateway.commands.run(f"cd {HOME}/kyc && PYTHONPATH={HOME}/kyc {PY} -m experiments.run_gateway "
                         f"{HOME}/settings.json --port 8080 > {HOME}/gateway.log 2>&1",
                         background=True, timeout=0)
    url = f"https://{gateway.get_host(8080)}"
    headers = {"e2b-traffic-access-token": gateway.traffic_access_token} if gateway.traffic_access_token else {}
    for _ in range(60):
        try:
            if httpx.get(f"{url}/stats", headers=headers, timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(1)
    else:
        raise SystemExit("gateway did not start:\n" + run(gateway, f"cat {HOME}/gateway.log"))
    loadgen = create("cc-kyc-loadgen", envs={"KYC_GATEWAY_HEADERS": json.dumps(headers),
                                            "KYC_TOKEN": secret["worker_token"]})
    files = workers["files_url"]
    started = time.perf_counter()
    run(loadgen, f"cd {HOME} && {PY} -c \"import os,urllib.request,urllib.parse;"
                 f"urllib.request.urlretrieve('{files}?name={args.workload}&token='"
                 f"+urllib.parse.quote(os.environ['KYC_TOKEN']), 'w.tar')\" && tar xf w.tar && rm w.tar", timeout=900)
    print("workload downloaded in", round(time.perf_counter() - started, 1), "s")
    STATE.write_text(json.dumps({"gateway": gateway.sandbox_id, "loadgen": loadgen.sandbox_id, "gateway_url": url,
                                 "workers": workers, "workload": args.workload, "created": time.time()}, indent=2))
    print("gateway", url)


def connect(key: str) -> Sandbox:
    return Sandbox.connect(state()[key])


def gateway_post(path: str, body: dict, timeout: float = 600) -> dict:
    gateway = connect("gateway")
    headers = {"x-kyc-admin": tokens()["admin_token"]}
    if gateway.traffic_access_token:
        headers["e2b-traffic-access-token"] = gateway.traffic_access_token
    response = httpx.post(f"{state()['gateway_url']}{path}", json=body, headers=headers, timeout=timeout)
    response.raise_for_status()
    return response.json()


def cmd_configure(args):
    print(json.dumps(gateway_post("/configure", json.loads(args.update))))


def out_dir(session: str) -> Path:
    path = ROOT / "outputs/serving" / session
    path.mkdir(parents=True, exist_ok=True)
    return path


def node_info(sb) -> dict:
    script = ("import os,platform,json;print(json.dumps({'cpus':os.cpu_count(),'python':platform.python_version(),"
              "'cpu_model':[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]}))")
    return json.loads(run(sb, f"{PY} -c \"{script}\""))


CURL_FORMAT = ('{"dns": %{time_namelookup}, "tcp": %{time_connect}, "tls": %{time_appconnect}, '
               '"first_byte": %{time_starttransfer}, "total": %{time_total}, "remote_ip": "%{remote_ip}"}\\n')


def curl_phases(sb, url: str, header_python: str, repeats: int = 5) -> list:
    """Fresh-connection DNS/TCP/TLS/first-byte timings (seconds) from a node; header built on the node."""
    command = (f"H=$({PY} -c '{header_python}'); for i in $(seq {repeats}); do "
               f"curl -s -o /dev/null -H \"$H\" -w '{CURL_FORMAT}' {url}; done")
    return [json.loads(line) for line in run(sb, command, timeout=300).splitlines() if line.strip()]


def location(sb) -> dict:
    """Public egress location of a node (city/region/network operator), from ipinfo.io."""
    text = run(sb, "curl -s https://ipinfo.io/json")
    data = json.loads(text)
    return {k: data.get(k) for k in ("city", "region", "country", "org")}


def worker_stats(gateway: Sandbox, urls: list[str]) -> dict:
    """Each worker's /stats as seen from the gateway: node label (GPU@region), counters, startup timings."""
    script = ("import json,sys,httpx;t=json.load(open('/home/user/settings.json'))['worker_token'];"
              "print(json.dumps({u:httpx.get(u+'/stats',headers={'x-kyc-token':t},timeout=60).json() "
              "for u in sys.argv[1:]}))")
    gateway.files.write(f"{HOME}/worker_stats.py", script)
    return json.loads(run(gateway, f"{PY} {HOME}/worker_stats.py {' '.join(urls)}"))


def cmd_stats(args):
    print(json.dumps(worker_stats(connect("gateway"), sorted({u for pool in state()["workers"]["pools"].values()
                                                               for u in pool})), indent=1))


def cmd_probe(args):
    out = out_dir(args.session)
    sizes = args.sizes
    gateway_rows = gateway_post("/probe", {"repeats": args.repeats, "sizes": sizes, "gap_s": args.gap},
                                timeout=1800)["rows"]
    gateway = connect("gateway")
    worker_header = ("import json;print(\"x-kyc-token: \"+json.load(open(\"/home/user/settings.json\"))"
                     "[\"worker_token\"])")
    ingress_header = ("import json,os;d=json.loads(os.environ[\"KYC_GATEWAY_HEADERS\"]);"
                      "print(\"\".join(k+\": \"+v for k,v in d.items()))")
    urls = sorted({u for pool in state()["workers"]["pools"].values() for u in pool})
    curl = {"gateway->" + u: curl_phases(gateway, f"{u}/stats", worker_header) for u in urls}
    loadgen = connect("loadgen")
    curl["client->gateway"] = curl_phases(loadgen, f"{state()['gateway_url']}/stats", ingress_header)
    run(loadgen, f"cd {HOME}/kyc && {PY} experiments/loadgen.py --gateway {state()['gateway_url']} --mode probe "
                 f"--requests {args.repeats} --warmup 2 --probe-sizes {' '.join(map(str, sizes))} "
                 f"--out {HOME}/probe.jsonl", timeout=900)
    client_rows = [json.loads(line) for line in loadgen.files.read(f"{HOME}/probe.jsonl").splitlines()[1:]]
    meta = {"name": args.name, "kind": "probe", "at": time.time(), "sizes": sizes, "repeats": args.repeats,
            "gap_s": args.gap,
            "gateway_node": {**node_info(gateway), **location(gateway)},
            "loadgen_node": {**node_info(loadgen), **location(loadgen)},
            "workers": state()["workers"]["pools"], "worker_stats": worker_stats(gateway, urls)}
    (out / f"{args.name}.json").write_text(json.dumps({"meta": meta, "gateway_to_worker": gateway_rows,
                                                       "client_to_gateway": client_rows, "curl": curl}, indent=1))
    print("wrote", out / f"{args.name}.json")


def cmd_load(args):
    out = out_dir(args.session)
    loadgen = connect("loadgen")
    remote = f"{HOME}/{args.name}.jsonl"
    extra = " ".join(a for a in args.loadgen if a != "--")
    started = time.perf_counter()
    summary = run(loadgen, f"cd {HOME}/kyc && {PY} experiments/loadgen.py --gateway {state()['gateway_url']} "
                           f"--workload {HOME}/{args.workload_dir} --out {remote} {extra}", timeout=3300)
    (out / f"{args.name}.jsonl").write_text(loadgen.files.read(remote))
    meta = {"name": args.name, "kind": "load", "loadgen_args": args.loadgen, "summary": summary.strip(),
            "workload_dir": args.workload_dir,
            "wall_s": time.perf_counter() - started, "gateway_settings": args.settings_note,
            "workers": state()["workers"]["pools"]}
    (out / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(summary.strip())


def cmd_fetch(args):
    """Download another workload tar from the files app into DIR on the load generator (between runs only)."""
    loadgen = connect("loadgen")
    files = state()["workers"]["files_url"]
    started = time.perf_counter()
    run(loadgen, f"mkdir -p {HOME}/{args.dir} && cd {HOME}/{args.dir} && {PY} -c \"import os,urllib.request,"
                 f"urllib.parse;urllib.request.urlretrieve('{files}?name={args.name}&token='"
                 f"+urllib.parse.quote(os.environ['KYC_TOKEN']), 'w.tar')\" && tar xf w.tar && rm w.tar "
                 f"&& mv workload/* . && rmdir workload", timeout=900)
    print(args.name, "downloaded into", args.dir, "in", round(time.perf_counter() - started, 1), "s")


def cmd_sync(args):
    """Re-upload the node code; the running gateway keeps its old code until restarted."""
    for key in ("gateway", "loadgen"):
        sb = connect(key)
        sb.files.write(f"{HOME}/code.tgz", code_tarball())
        run(sb, f"cd {HOME} && tar xzf code.tgz")
    print("synced code to both nodes")


def cmd_restart(args):
    """Restart the gateway process with its original settings.json (drops /configure changes)."""
    gateway = connect("gateway")
    run(gateway, "pkill -f '[e]xperiments.run_gateway'; sleep 1; true")
    gateway.commands.run(f"cd {HOME}/kyc && PYTHONPATH={HOME}/kyc {PY} -m experiments.run_gateway "
                         f"{HOME}/settings.json --port 8080 > {HOME}/gateway.log 2>&1",
                         background=True, timeout=0)
    headers = {"e2b-traffic-access-token": gateway.traffic_access_token} if gateway.traffic_access_token else {}
    for _ in range(60):
        try:
            if httpx.get(f"{state()['gateway_url']}/stats", headers=headers, timeout=5).status_code == 200:
                print("gateway restarted")
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise SystemExit("gateway did not restart:\n" + run(gateway, f"tail -30 {HOME}/gateway.log"))


def cmd_refresh(args):
    for key in ("gateway", "loadgen"):
        sb = connect(key)
        sb.pause()
        Sandbox.connect(state()[key], timeout=3600)
    print("paused and resumed both nodes")


def cmd_exec(args):
    print(run(connect(args.node), args.command, timeout=args.timeout))


def cmd_down(args):
    current = state()
    for key in ("gateway", "loadgen"):
        try:
            print(key, Sandbox.kill(current[key]))
        except Exception as error:  # already gone
            print(key, type(error).__name__)
    STATE.unlink()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("template").set_defaults(f=cmd_template)
    p = sub.add_parser("up")
    p.add_argument("--workers", required=True, help="JSON: {files_url, pools: {cheap: [...], expensive: [...]}}")
    p.add_argument("--settings", help="JSON file with gateway settings overrides (policy, limits)")
    p.add_argument("--workload", default="test-png1.tar")
    p.set_defaults(f=cmd_up)
    p = sub.add_parser("configure")
    p.add_argument("update")
    p.set_defaults(f=cmd_configure)
    p = sub.add_parser("probe")
    p.add_argument("session")
    p.add_argument("name")
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--gap", type=float, default=0.0, help="idle seconds between gateway->worker probe calls")
    p.add_argument("--sizes", type=int, nargs="+", default=[0, 100_000, 1_000_000, 2_000_000])
    p.set_defaults(f=cmd_probe)
    p = sub.add_parser("load")
    p.add_argument("session")
    p.add_argument("name")
    p.add_argument("--settings-note", default="")
    p.add_argument("--workload-dir", default="workload")
    p.add_argument("loadgen", nargs=argparse.REMAINDER)
    p.set_defaults(f=cmd_load)
    sub.add_parser("refresh").set_defaults(f=cmd_refresh)
    sub.add_parser("sync").set_defaults(f=cmd_sync)
    sub.add_parser("restart").set_defaults(f=cmd_restart)
    sub.add_parser("stats").set_defaults(f=cmd_stats)
    p = sub.add_parser("fetch")
    p.add_argument("name")
    p.add_argument("dir")
    p.set_defaults(f=cmd_fetch)
    p = sub.add_parser("exec")
    p.add_argument("node", choices=("gateway", "loadgen"))
    p.add_argument("command")
    p.add_argument("--timeout", type=int, default=120)
    p.set_defaults(f=cmd_exec)
    sub.add_parser("down").set_defaults(f=cmd_down)
    args = parser.parse_args()
    if getattr(args, "loadgen", None) and args.loadgen[:1] == ["--"]:
        args.loadgen = args.loadgen[1:]
    args.f(args)


if __name__ == "__main__":
    main()
