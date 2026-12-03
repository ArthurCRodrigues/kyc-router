"""Draw the README's illustrations as SVG files in docs/figures/readme/.

    PYTHONPATH=src:. .venv/bin/python -m experiments.readme_figures

Diagrams (the hero, architecture, readers, trajectory) are drawn from the
facts recorded in the phase records. The two charts (request anatomy, results)
and every accuracy, latency, and cost number read the tracked tables
(results/final/main_comparison.csv, results/serving/runs.csv), so rerunning
this script after an analysis change keeps the README honest. Colors follow
one fixed assignment: OCR blue, VLM orange, Donut violet, router/gateway teal.
"""

from html import escape
from pathlib import Path

import pandas as pd

from .donut_workshop import ROOT

OUT = ROOT / "docs/figures/readme"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

INK, INK2, INK3 = "#191919", "#555d68", "#7b838e"
LINE, GRID, PANEL, CARD = "#c9ced6", "#eceff2", "#f6f7f9", "#ffffff"
OCR, VLM, DONUT, ROUTER = "#257de0", "#f47230", "#6a4ce2", "#00b894"
OCR_BG, VLM_BG, DONUT_BG, ROUTER_BG = "#e8f1fc", "#fdeee6", "#efecfc", "#e3f6f1"


# ---------------------------------------------------------------- primitives
def svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="t d" font-family="{FONT}">',
        f"<title id=\"t\">{escape(title)}</title><desc id=\"d\">{escape(desc)}</desc>",
        "<defs>",
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker>',
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="14" fill="{CARD}" stroke="{LINE}"/>',
        *body,
        "</svg>",
    ]) + "\n"


def text(x, y, s, size=12.5, weight=400, fill=INK2, anchor="start", family=None, extra="") -> str:
    fam = f' font-family="{family}"' if family else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{fam}{extra}>{escape(str(s))}</text>')


def box(x, y, w, h, fill=CARD, stroke=LINE, rx=10, width=1.5, dash=None) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}"{d}/>')


def arrow(points: list[tuple[float, float]], color=INK2, width=1.6, dash=None) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    path = "M" + " L".join(f"{x},{y}" for x, y in points)
    return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{d} '
            f'marker-end="url(#arrow)"/>')


def heading(title: str, subtitle: str) -> list[str]:
    return [text(28, 36, title, 17, 700, INK), text(28, 57, subtitle, 13, 400, INK2)]


def id_card(x, y, w=130, h=84) -> list[str]:
    """A schematic identity card: photo block and text lines."""
    lines = [box(x, y, w, h, PANEL, "#aab2bc", 8, 1.2),
             f'<rect x="{x + 10}" y="{y + 13}" width="{w * 0.26:.0f}" height="{h * 0.52:.0f}" rx="3" fill="#dfe3e8"/>']
    for i, frac in enumerate((0.9, 0.7, 0.8, 0.55)):
        lx = x + 10 + w * 0.26 + 10
        lw = (w - (lx - x) - 10) * frac
        lines.append(f'<rect x="{lx:.0f}" y="{y + 15 + i * 12}" width="{lw:.0f}" height="5" rx="2.5" fill="#c9ced6"/>')
    lines.append(f'<rect x="{x + 10}" y="{y + h - 16}" width="{w - 20}" height="5" rx="2.5" fill="#dfe3e8"/>')
    return lines


def pct(v: float, digits: int = 2) -> str:
    return f"{100 * v:.{digits}f}%"


# ---------------------------------------------------------------- data
def load():
    final = pd.read_csv(ROOT / "results/final/main_comparison.csv")
    runs = pd.read_csv(ROOT / "results/serving/runs.csv").set_index("run")
    v1 = final[final.pair == "v1_ocr_donut"].set_index("strategy")
    v2 = final[final.pair == "v2_ocr_vlm"].set_index("strategy")
    probes = pd.read_csv(ROOT / "results/serving/probes.csv")
    probes = probes[(probes.session == "e0-network") & (probes.run == "probe-main")]
    return v1, v2, runs[runs.session == "e3-concurrency"], probes


def hop_range(probes, hop: str, target: str) -> str:
    """Median round trip over the probed payload sizes (0-2 MB), as 'a–b ms'."""
    cell = probes[(probes.hop == hop) & probes.target.str.contains(target)]["median"]
    lo, hi = round(cell.min()), round(cell.max())
    return f"{lo} ms" if lo == hi else f"{lo}–{hi} ms"


# ---------------------------------------------------------------- figures
def hero(v2) -> str:
    c, vlm = v2.loc["cascade"], v2.loc["always_expensive"]
    share = c.expensive_usage
    body = heading("How one card is read",
                   "The OCR-first cascade: the cheap reader answers first; the expensive one only gets the cards OCR fails")
    body += id_card(28, 120)
    body += [text(93, 228, "ID card photo", 13.5, 700, INK, "middle"),
             text(93, 246, "rectified to 1084 × 680", 12, 400, INK2, "middle"),
             arrow([(166, 162), (196, 162)])]
    body += [box(200, 122, 170, 80, OCR_BG, OCR),
             text(285, 152, "OCR", 16, 700, INK, "middle"),
             text(285, 171, "TrOCR on 7 field crops", 12.5, 400, INK2, "middle"),
             text(285, 188, "≈ 0.3 s per card", 12.5, 400, INK2, "middle"),
             arrow([(370, 162), (408, 162)])]
    body += [f'<polygon points="412,162 490,104 568,162 490,220" fill="{CARD}" stroke="{INK2}" stroke-width="1.5"/>',
             text(490, 157, "Is OCR's answer", 12.5, 400, INK2, "middle"),
             text(490, 175, "valid?", 14, 700, INK, "middle")]
    body += [arrow([(568, 162), (690, 162)], ROUTER, 2.2),
             text(629, 151, f"yes · {pct(1 - share, 1)}", 12.5, 700, INK, "middle")]
    body += [box(694, 122, 160, 80, PANEL, INK2),
             text(774, 152, "Structured fields", 14, 700, INK, "middle"),
             text(774, 171, "names, number, dates,", 12, 400, INK2, "middle"),
             text(774, 188, "nationality, sex", 12, 400, INK2, "middle")]
    body += [arrow([(490, 220), (490, 262)], VLM, 2.2),
             text(500, 247, f"no · {pct(share, 1)}", 12.5, 700, INK)]
    body += [box(405, 266, 170, 74, VLM_BG, VLM),
             text(490, 293, "VLM", 16, 700, INK, "middle"),
             text(490, 311, "Qwen3-VL-4B, whole card", 12.5, 400, INK2, "middle"),
             text(490, 328, "≈ 4–5 s per card", 12.5, 400, INK2, "middle"),
             arrow([(575, 303), (774, 303), (774, 206)], VLM, 2.2)]
    body += [text(28, 364, "“Valid” means every field passes its format rules and dates are real dates. "
                           "No image feature is needed.", 12, 400, INK3),
             text(28, 383, f"Sealed test split: {pct(c.macro_field_em)} of fields correct (the VLM alone: "
                           f"{pct(vlm.macro_field_em)}), with only {pct(share, 1)} of cards sent to the VLM.",
                  12.5, 400, INK2)]
    return svg(880, 402, "How one card is read: the OCR-first cascade",
               "An ID card image goes to OCR. If OCR's answer passes validation, it is returned; otherwise the card "
               "is sent to the vision-language model, whose answer is returned.", body)


def architecture(runs, probes) -> str:
    ocr_net = hop_range(probes, "gateway->worker", "kyc-ocr-a")
    vlm_net = hop_range(probes, "gateway->worker", "kyc-vlm-a")
    upload = probes[(probes.hop == "client->gateway") & (probes.bytes == 1_000_000)]["median"].iloc[0]
    ocr_inf = runs.loc["always_cheap-c1", "median_hop0_worker_inference_ms"] / 1000
    vlm_inf = runs.loc["always_expensive-c1", "median_hop0_worker_inference_ms"] / 1000
    body = heading("The router as a distributed system",
                   "Four roles on separate machines, two cloud providers, every hop timed")
    # E2B side
    body += [box(20, 78, 370, 338, PANEL, LINE, 12, 1.2, "6 4"),
             text(38, 101, "E2B sandboxes · CPU · Ashburn, Virginia", 12.5, 700, INK2)]
    body += [box(40, 116, 330, 80, CARD, INK2),
             text(58, 142, "Load generator", 14.5, 700, INK),
             text(58, 162, "replays test cards: fixed users or Poisson arrivals", 12, 400, INK2),
             text(58, 180, "measures what a user waits, end to end", 12, 400, INK3)]
    body += [arrow([(110, 196), (110, 244)]),
             text(124, 216, "HTTPS through E2B's ingress proxy", 12, 700, INK),
             text(124, 233, f"≈ {upload:.0f} ms to upload one 1 MB card", 12, 400, INK2)]
    body += [box(40, 248, 330, 148, ROUTER_BG, ROUTER),
             text(58, 274, "Gateway", 14.5, 700, INK)]
    chips = [("decode", 48), ("5 features", 68), ("policy", 46), ("balance", 54), ("fall back", 60)]
    cx = 58
    for i, (label, w) in enumerate(chips):
        body += [box(cx, 288, w, 26, CARD, ROUTER, 13, 1.2), text(cx + w / 2, 305, label, 11, 600, INK, "middle")]
        if i < len(chips) - 1:
            body.append(text(cx + w + 3, 305, "›", 13, 700, INK3, "middle"))
        cx += w + 6
    body += [text(58, 340, "counts requests in flight per pool", 12, 400, INK2),
             text(58, 358, "network = its upstream call − the worker's", 12, 400, INK2),
             text(58, 376, "handler time: one clock, so no clock skew", 12, 400, INK3)]
    # Modal side
    body += [box(410, 78, 450, 338, PANEL, LINE, 12, 1.2, "6 4"),
             text(428, 101, "Modal · serverless GPUs · one container per node", 12.5, 700, INK2),
             box(428, 116, 28, 280, "#e9ecf0", LINE, 7, 1.2),
             text(442, 256, "Modal edge proxy · TLS + worker token", 11.5, 600, INK2, "middle",
                  extra=' transform="rotate(-90 442 256)"')]
    workers = [(116, OCR_BG, OCR, None, "OCR worker · Tesla T4 · us-east", "queue → TrOCR on 7 crops",
                f"round trip {ocr_net} · inference ≈ {ocr_inf:.2f} s"),
               (210, VLM_BG, VLM, None, "VLM worker · NVIDIA L4 · us-central", "queue → Qwen3-VL-4B",
                f"round trip {vlm_net} · inference ≈ {vlm_inf:.1f} s"),
               (304, CARD, VLM, "5 4", "2nd VLM worker · A10G · us-west", "added for the balancing experiment",
                "inference ≈ 3.0 s (faster and cheaper per card)")]
    for y, fill, stroke, dash, title, line1, line2 in workers:
        body += [box(476, y, 368, 84, fill, stroke, 10, 1.5, dash),
                 text(494, y + 26, title, 13.5, 700, INK),
                 text(494, y + 46, line1, 12, 400, INK2),
                 text(494, y + 65, line2, 12, 400, INK3)]
    for y_from, y_to, color, dash in ((330, 158, OCR, None), (352, 252, VLM, None), (374, 346, VLM, "5 4")):
        body.append(arrow([(372, y_from), (472, y_to)], color, 2, dash))
    body += [text(28, 440, "Pools have a fixed size, so queues stay visible instead of being hidden by autoscaling. "
                           "Placement is read from", 12, 400, INK2),
             text(28, 457, "inside each worker: an unpinned GPU once landed in Asia and added ≈ 0.5 s to every "
                           "request.", 12, 400, INK2)]
    return svg(880, 478, "Distributed architecture",
               "A load generator and a gateway run on E2B CPU sandboxes in Virginia. The gateway calls an OCR worker "
               "on a Modal T4 and VLM workers on a Modal L4 (and an A10G in one experiment) through Modal's edge "
               "proxy.", body)


def readers(v1, v2) -> str:
    body = heading("Three ways to read a card",
                   "Same canonical image, same seven fields, same exact-match scorer")
    cols = [
        (20, OCR_BG, OCR, "OCR", "TrOCR, fine-tuned", "reads each known field crop", "separately, then validates",
         v2.loc["always_cheap"], "GTX 1650"),
        (300, DONUT_BG, DONUT, "Donut", "fine-tuned, OCR-free", "reads the whole card into one", "tagged sequence",
         v1.loc["always_expensive"], "GTX 1650"),
        (580, VLM_BG, VLM, "VLM", "Qwen3-VL-4B, zero-shot", "follows a written instruction:", "“return the 7 fields as JSON”",
         v2.loc["always_expensive"], "L4"),
    ]
    for x, bg, color, name, sub, line1, line2, row, gpu in cols:
        body += [box(x, 76, 280, 266, CARD, LINE, 12, 1.2),
                 f'<rect x="{x}" y="76" width="280" height="96" rx="12" fill="{bg}"/>',
                 f'<rect x="{x}" y="160" width="280" height="12" fill="{bg}"/>']
        body += id_card(x + 22, 94, 104, 64)
        body.append(arrow([(x + 134, 126), (x + 158, 126)], color, 2))
        if name == "OCR":
            for dx, dy, w in ((52, 106, 60), (52, 118, 46), (52, 130, 52)):
                body.append(f'<rect x="{x + dx}" y="{dy}" width="{w}" height="8" rx="2" fill="none" '
                            f'stroke="{OCR}" stroke-width="1.4"/>')
            body += [text(x + 166, 112, "surname", 11, 400, INK2, family=MONO),
                     text(x + 166, 128, "given_names", 11, 400, INK2, family=MONO),
                     text(x + 166, 144, "… 7 crops", 11, 400, INK2, family=MONO)]
        elif name == "Donut":
            body += [text(x + 166, 112, "<s_surname>", 11, 400, INK2, family=MONO),
                     text(x + 166, 128, " Gacaferi", 11, 600, INK, family=MONO),
                     text(x + 166, 144, "</s_surname>…", 11, 400, INK2, family=MONO)]
        else:
            body += [text(x + 166, 112, "{\"surname\":", 11, 400, INK2, family=MONO),
                     text(x + 166, 128, " \"Gacaferi\",", 11, 600, INK, family=MONO),
                     text(x + 166, 144, " …}", 11, 400, INK2, family=MONO)]
        name_w = {"OCR": 40, "Donut": 54, "VLM": 40}[name]
        body += [text(x + 20, 200, name, 17, 700, INK), text(x + 20 + name_w + 10, 200, sub, 12.5, 400, INK2),
                 text(x + 20, 222, line1, 12.5, 400, INK2), text(x + 20, 240, line2, 12.5, 400, INK2),
                 f'<line x1="{x + 20}" y1="258" x2="{x + 260}" y2="258" stroke="{GRID}" stroke-width="1.5"/>',
                 text(x + 20, 292, pct(row.macro_field_em), 24, 700, INK),
                 text(x + 20, 312, "test fields correct", 12, 400, INK2),
                 text(x + 160, 292, f"{row.mean_latency_ms / 1000:.1f} s", 24, 700, INK),
                 text(x + 160, 312, f"per card ({gpu})", 12, 400, INK2),
                 f'<rect x="{x + 20}" y="324" width="{240 * row.macro_field_em:.1f}" height="6" rx="3" fill="{color}"/>']
    body += [text(28, 370, "Latency is the mean per card measured in the benchmark. Donut was the first "
                           "expensive path (contract v1); the VLM", 12, 400, INK3),
             text(28, 387, "replaced it in contract v2 because it beats OCR, which Donut did not.", 12, 400, INK3)]
    return svg(880, 404, "The three readers", "OCR reads field crops, Donut reads the whole card into a tagged "
               "sequence, and the VLM follows a JSON instruction. Test accuracy and latency are shown for each.", body)


def anatomy(runs) -> str:
    body = heading("Where one request's time goes",
                   "Median parts of a served request at one user; for OCR, moving the image costs more than reading it")
    colors = {"upload": "#6b7480", "cpu": ROUTER, "network": "#aab2bc"}
    rows = [("always_cheap-c1", "Always OCR", OCR), ("always_expensive-c1", "Always VLM", VLM)]
    for i, (run, label, gpu_color) in enumerate(rows):
        r = runs.loc[run]
        parts = [("upload", "upload", r.median_ingress_upload_ms),
                 ("cpu", "decode + features", r.median_gateway_decode_ms + r.median_gateway_features_ms),
                 ("network", "network", r.median_hop0_network_ms),
                 ("cpu", "decode", r.median_hop0_worker_decode_ms),
                 ("gpu", "inference", r.median_hop0_worker_inference_ms)]
        total = sum(p[2] for p in parts)
        y = 96 + i * 78
        body += [text(28, y + 15, label, 14, 700, INK), text(28, y + 33, f"{r.p50_ms:,.0f} ms median", 12.5, 400, INK2)]
        x, width = 190.0, 662.0
        for kind, name, ms in parts:
            w = width * ms / total
            fill = gpu_color if kind == "gpu" else colors[kind]
            body.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 0.8):.1f}" height="32" rx="4" fill="{fill}"/>')
            if w > 64:
                body.append(text(x + w / 2 - 1, y + 21, f"{name} {ms:,.0f} ms", 11.5, 600, "#ffffff", "middle"))
            x += w
    legend = [("#6b7480", "upload through E2B's ingress"), (ROUTER, "CPU: decode, quality features"),
              ("#aab2bc", "gateway → worker network"), (OCR, "OCR inference (T4)"), (VLM, "VLM inference (L4)")]
    for i, (color, name) in enumerate(legend):
        lx, ly = 28 + (i % 3) * 270, 258 + (i // 3) * 22
        body += [f'<rect x="{lx}" y="{ly}" width="12" height="12" rx="3" fill="{color}"/>', text(lx + 18, ly + 11, name, 12)]
    ocr = runs.loc["always_cheap-c1"]
    share = 1 - ocr.median_hop0_worker_inference_ms / ocr.p50_ms
    body.append(text(28, 322, f"For OCR, {pct(share, 0)} of the request is not the model. Routing to the cheap path "
                              "saves GPU time far more than it saves latency.", 12.5, 400, INK2))
    return svg(880, 342, "Request anatomy", "Stacked bars of the median parts of one served request for Always OCR "
               "and Always VLM, each scaled to its own total.", body)


def results(v2, runs) -> str:
    body = heading("What routing buys",
                   "Accuracy and VLM use on the sealed test split; latency and cost served to 8 concurrent users")
    rows = [("always_cheap", "Always OCR", OCR), ("cascade", "OCR-first cascade", ROUTER),
            ("always_expensive", "Always VLM", VLM)]
    ys = [128, 170, 212]
    for (key, label, color), y in zip(rows, ys):
        body += [f'<circle cx="34" cy="{y}" r="6" fill="{color}"/>', text(48, y + 5, label, 13.5, 700, INK)]
    panels = [(200, "Fields correct (95% CI)"), (370, "Cards sent to the VLM"), (540, "p99 latency"),
              (710, "Cost per 1,000 requests")]
    for x, title in panels:
        body += [text(x, 96, title, 12.5, 700, INK2),
                 f'<line x1="{x}" y1="106" x2="{x}" y2="234" stroke="{LINE}" stroke-width="1"/>']
    # panel 1: dot plot with CI, axis 93-100%
    lo, hi, x0, w0 = 0.93, 1.00, 200, 150

    def sx(v):
        return x0 + w0 * (v - lo) / (hi - lo)
    for t in (0.94, 0.96, 0.98, 1.00):
        body += [f'<line x1="{sx(t):.1f}" y1="106" x2="{sx(t):.1f}" y2="234" stroke="{GRID}"/>',
                 text(sx(t), 252, f"{t * 100:.0f}%", 11, 400, INK3, "middle")]
    for (key, _, color), y in zip(rows, ys):
        r = v2.loc[key]
        body += [f'<line x1="{sx(r.macro_field_em_ci_low):.1f}" y1="{y}" x2="{sx(r.macro_field_em_ci_high):.1f}" '
                 f'y2="{y}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>',
                 f'<circle cx="{sx(r.macro_field_em):.1f}" cy="{y}" r="6" fill="{color}" stroke="{CARD}" stroke-width="2"/>',
                 text(sx(r.macro_field_em), y - 11, pct(r.macro_field_em), 11.5, 700, INK, "middle")]

    def bars(x, values, fmt, vmax):
        out = []
        for (_, _, color), y, v in zip(rows, ys, values):
            w = 110 * v / vmax
            out.append(f'<rect x="{x}" y="{y - 9}" width="{max(w, 1.5):.1f}" height="18" rx="4" fill="{color}"/>')
            out.append(text(x + max(w, 1.5) + 6, y + 4.5, fmt(v), 12, 700, INK))
        return out
    usage = [v2.loc[k].expensive_usage for k, _, _ in rows]
    served = {"always_cheap": "always_cheap-c8", "cascade": "cascade-c8", "always_expensive": "always_expensive-c8"}
    p99 = [runs.loc[served[k], "p99_ms"] / 1000 for k, _, _ in rows]
    cost = [runs.loc[served[k], "usd_per_1000_requests"] for k, _, _ in rows]
    body += bars(370, usage, lambda v: pct(v, 1), 1.0)
    body += bars(540, p99, lambda v: f"{v:.1f} s", max(p99))
    body += bars(710, cost, lambda v: f"${v:.2f}", max(cost))
    c, e = runs.loc["cascade-c8"], runs.loc["always_expensive-c8"]
    body += [text(28, 284, f"The cascade keeps {v2.loc['cascade'].macro_field_em / v2.loc['always_expensive'].macro_field_em:.1%}"
                           f" of the VLM's accuracy, calls it {1 / v2.loc['cascade'].expensive_usage:.0f}× less often, "
                           f"and serves {c.throughput_rps / e.throughput_rps:.1f}× the throughput.", 12.5, 700, INK),
             text(28, 304, "CI: bootstrap over identities. Served: one T4 + one L4, closed loop, first 60 test cards "
                           "(Always VLM: 30). Cost: list price,", 12, 400, INK3),
             text(28, 321, "idle capacity included. The cascade missed its accuracy target on the validation split; "
                           "see the routing report.", 12, 400, INK3)]
    return svg(880, 342, "What routing buys", "Four small panels comparing Always OCR, the OCR-first cascade, and "
               "Always VLM on test accuracy, VLM usage, served p99 latency, and served cost.", body)


def trajectory() -> str:
    body = heading("How the project got here", "Each phase froze its decisions before the next one used them")
    steps = [("0", "Contract", "fields, splits, metrics", INK2), ("1", "Explore", "MIDV-2020, Albanian ID", INK2),
             ("2", "Rectify", "every card → 1084 × 680", INK2), ("3", "OCR", "66% → 92% (validation)", OCR),
             ("4", "Donut", "OCR-free, 91.9%", DONUT), ("5", "Benchmark", "2,700 damaged cards", INK2),
             ("5b", "VLM", "99.7% (validation)", VLM), ("6", "Router", "frozen, test opened once", ROUTER),
             ("7", "Serving", "4 machines, 2 clouds", ROUTER), ("8", "Write-up", "the final statement", INK)]
    x0, x1, y = 60, 820, 156
    body.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="{LINE}" stroke-width="3" stroke-linecap="round"/>')
    for i, (num, name, note, color) in enumerate(steps):
        x = x0 + (x1 - x0) * i / (len(steps) - 1)
        body += [f'<circle cx="{x:.1f}" cy="{y}" r="17" fill="{CARD}" stroke="{color}" stroke-width="2.5"/>',
                 text(x, y + 5, num, 13, 700, INK, "middle")]
        ty = y - 54 if i % 2 == 0 else y + 44
        body += [f'<line x1="{x:.1f}" y1="{y - 17 if i % 2 == 0 else y + 17}" x2="{x:.1f}" '
                 f'y2="{y - 34 if i % 2 == 0 else y + 26}" stroke="{LINE}" stroke-width="1.5"/>',
                 text(x, ty, name, 13.5, 700, INK, "middle"), text(x, ty + 18, note, 11.5, 400, INK2, "middle")]
    return svg(880, 252, "Project trajectory", "A timeline of phases 0 to 8: contract, exploration, rectification, "
               "OCR, Donut, benchmark, VLM, router, serving, and write-up.", body)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v1, v2, runs, probes = load()
    figures = {"hero.svg": hero(v2), "architecture.svg": architecture(runs, probes), "readers.svg": readers(v1, v2),
               "request-anatomy.svg": anatomy(runs), "results.svg": results(v2, runs), "trajectory.svg": trajectory()}
    for name, content in figures.items():
        (OUT / name).write_text(content)
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
