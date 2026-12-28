"""Write every number in README.md from the files in results/.

    python scripts/render_readme_tables.py

The README marks each generated block with BEGIN/END GENERATED comments. tests/test_readme.py
fails if a block no longer matches results/.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "results"
BLOCK = re.compile(
    r"<!-- BEGIN GENERATED: (\w+) -->\n.*?<!-- END GENERATED: \1 -->", re.DOTALL
)

VARIANTS = {
    "static": "Static limits",
    "l1": "L1 guards only",
    "l2": "L2 statistical only",
    "last_value": "Last-value forecaster + threshold",
    "l3_fp32": "L3 TCN FP32",
    "l3_int8": "L3 TCN INT8",
    "hybrid_fp32": "Hybrid FP32 (served)",
    "hybrid_int8": "Hybrid INT8",
}
MODES = {
    "drift": "Gradual drift",
    "frozen": "Frozen sensor",
    "replay": "Replay",
    "stealth_bias": "Stealthy bias",
    "noise_burst": "Noise burst",
}


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def num(x, places: int = 3) -> str:
    return "–" if x is None else f"{x:.{places}f}"


def ci(value: float, bounds: list[float], places: int = 3) -> str:
    return f"{num(value, places)} [{num(bounds[0], places)}, {num(bounds[1], places)}]"


def headline(r: dict) -> str:
    test, faults = r["test_eval"], r["fault_campaign"]
    hybrid = test["variants"]["hybrid_fp32"]["all"]
    static = test["variants"]["static"]["all"]
    cells = {(c["mode"], c["severity"]): c for c in faults["cells"]}

    def versus(a: float, b: float) -> str:
        return "higher" if a > b else "lower" if a < b else "equal"

    frozen = cells["frozen", 1.0]
    alarms = [faults["false_alarms"][s]["fa_per_1000"] for s in ("hybrid", "static")]
    return "\n".join([
        f"On {hybrid['channels']} held-out channels with {hybrid['events']} labeled events, "
        "served hybrid engine against static limits:",
        "",
        f"- Event recall is **{versus(hybrid['event_recall'], static['event_recall'])}**: "
        f"{num(hybrid['event_recall'])} against {num(static['event_recall'])}.",
        f"- Event precision is **{versus(hybrid['event_precision'], static['event_precision'])}**: "
        f"{num(hybrid['event_precision'])} against {num(static['event_precision'])}.",
        f"- Event F1 is **{versus(hybrid['event_f1'], static['event_f1'])}**: "
        f"{num(hybrid['event_f1'])} against {num(static['event_f1'])}.",
        f"- Injected frozen sensor: {num(frozen['hybrid']['rate'])} detected against "
        f"{num(frozen['static']['rate'])}.",
        f"- False alarms on clean data are **{versus(*alarms)}**: {num(alarms[0])} against "
        f"{num(alarms[1])} per 1,000 frames.",
    ])


def ablation(r: dict) -> str:
    variants = r["test_eval"]["variants"]
    # two tables, so that no column (least of all the false alarms) is off screen on GitHub
    found, cost = [], []
    for key, name in VARIANTS.items():
        a = variants[key]["all"]
        bounds = a["ci95"]
        found.append([
            name,
            ci(a["event_recall"], bounds["event_recall"]),
            num(a["event_precision"]),
            ci(a["event_f1"], bounds["event_f1"]),
            ci(a["range_f1"], bounds["range_f1"]),
            ci(a["pr_auc"], bounds["pr_auc"]),
        ])
        cost.append([
            name,
            num(a["fa_per_1000"]),
            num(a["duty"]),
            f"{a['delay_median']:.0f} / {a['delay_p90']:.0f}",
        ])
    first = variants["static"]["all"]
    budget = r["test_eval"]["budget"]
    return "\n".join([
        "What it finds:",
        "",
        table(["Detector", "Event recall", "Precision", "Event F1", "Range F1", "PR-AUC"], found),
        "",
        "What it costs:",
        "",
        table(["Detector", "False alarms / 1k", "Alarm duty",
               "Delay median / p90 (frames)"], cost),
        "",
        f"Square brackets are 95% bootstrap intervals over channels. A random score would get a "
        f"PR-AUC of about {num(first['prevalence'])} (the prevalence). Delay counts detected "
        f"events only, so read it beside recall. Dev budget: at most "
        f"{budget['fa_per_1000']:g} false alarm per 1,000 nominal frames and "
        f"{100 * budget['duty']:g}% alarm duty.",
    ])


def versus_last_value(r: dict) -> str:
    names = {
        "event_recall": "Event recall",
        "event_f1": "Event F1",
        "range_f1": "Range F1",
        "pr_auc": "PR-AUC",
        "fa_per_1000": "False alarms / 1k",
        "duty": "Alarm duty",
    }
    against = r["test_eval"]["versus_last_value"]

    def cell(model: str, metric: str) -> str:
        entry = against[model][metric]
        low, high = entry["ci95"]
        verdict = "no clear difference" if low <= 0 <= high else "clear"
        return f"{ci(entry['difference'], entry['ci95'])}, {verdict}"

    rows = [[name, cell("l3_fp32", m), cell("l3_int8", m)] for m, name in names.items()]
    return table(["TCN minus last-value", "FP32", "INT8"], rows)


def breakdown(r: dict) -> str:
    variants = r["test_eval"]["variants"]
    shown = ["static", "last_value", "hybrid_fp32"]
    reference = variants["static"]
    rows = []
    for group, name in [("SMAP", "SMAP"), ("MSL", "MSL"), ("flat", "Flat train"),
                        ("non_flat", "Non-flat train")]:
        g = reference["breakdown"][group]
        rows.append([f"{name} ({g['channels']} channels, {g['events']} events)"] + [
            f"{num(variants[v]['breakdown'][group]['event_recall'])} / "
            f"{num(variants[v]['breakdown'][group]['event_precision'])} / "
            f"{num(variants[v]['breakdown'][group]['duty'])}" for v in shown
        ])
    classes = [[f"{name.title()} ({reference['by_class'][name]['events']} events)"]
               + [num(variants[v]["by_class"][name]["recall"]) for v in shown]
               for name in ("point", "contextual")]
    names = [VARIANTS[v] for v in shown]
    always = variants["hybrid_fp32"]
    return "\n".join([
        "Recall / precision / alarm duty:",
        "",
        table(["Channels", *names], rows),
        "",
        "Event recall by anomaly class:",
        "",
        table(["Class", *names], classes),
        "",
        f"The served hybrid is in alarm more than half the time on "
        f"{', '.join(always['always_on_channels'])}. Those channels hold "
        f"{always['events_in_always_on_channels']} of the events, which count as detected.",
    ])


def fault_matrix(r: dict) -> str:
    faults = r["fault_campaign"]
    rows = []
    for c in faults["cells"]:
        h, s = c["hybrid"], c["static"]
        level = "" if c["mode"] == "frozen" else f" {c['severity']:g}"
        difference = c["hybrid_minus_static"]
        rows.append([
            MODES[c["mode"]] + level,
            ci(h["rate"], h["rate_ci95"]),
            ci(s["rate"], s["rate_ci95"]),
            ci(difference["difference"], difference["ci95"]),
            f"{num(h['delay_median'], 0)} / {num(s['delay_median'], 0)}",
            f"{c['scored']} ({c['noop']})",
        ])
    hybrid, static = faults["false_alarms"]["hybrid"], faults["false_alarms"]["static"]
    guard = faults["replay_guard"]
    return "\n".join([
        table(["Fault and severity", "Hybrid detection rate", "Static detection rate",
               "Hybrid minus static", "Median frames to detect, hybrid / static",
               "Scored (no-op)"], rows),
        "",
        "False alarms on the clean copies:",
        "",
        table(["System", "False alarms / 1k", "Alarm duty"], [
            ["Hybrid", ci(hybrid["fa_per_1000"], hybrid["fa_per_1000_ci95"]), num(hybrid["duty"])],
            ["Static", ci(static["fa_per_1000"], static["fa_per_1000_ci95"]), num(static["duty"])],
        ]),
        "",
        f"The replay guard is eligible on {guard['eligible']} of {guard['channels']} test "
        "channels and abstains on the rest.",
    ])


def edge(r: dict) -> str:
    bench = r["edge_bench"]
    model, engine = bench["model"], bench["engine"]
    rows = []
    for spacecraft in ("smap", "msl"):
        export = model["export"][spacecraft]
        for kind in ("fp32", "int8"):
            alone = model["models"][spacecraft][kind]["threads"]["1"]["median"]
            full = engine["models"][spacecraft][kind]
            one = full["threads"]["1"]["median"]
            rows.append([
                f"{spacecraft.upper()} {kind.upper()}",
                num(export[f"{kind}_file_kb"], 0),
                num(export[f"{kind}_val_huber"], 4),
                f"{num(alone['p50_ms'])} / {num(alone['p95_ms'])} / {num(alone['p99_ms'])}",
                f"{num(one['p50_ms'])} / {num(one['p95_ms'])} / {num(one['p99_ms'])}",
                num(full["threads"]["1"]["rss_added_mb"], 1),
                f"{full['state_bytes']:,}",
            ])
    threads = list(engine["models"]["smap"]["fp32"]["threads"])
    sweep = [
        [f"{s.upper()} {k.upper()}"]
        + [num(engine["models"][s][k]["threads"][t]["median"]["p95_ms"]) for t in threads]
        for s in ("smap", "msl") for k in ("fp32", "int8")
    ]
    power = engine["power"]
    return "\n".join([
        table(["Model", "File (KB)", "Validation Huber", "Model only p50 / p95 / p99 (ms)",
               "Full engine p50 / p95 / p99 (ms)", "Memory added (MB)",
               "Engine state (bytes per channel)"], rows),
        "",
        "Full-engine p95 (ms) by ONNX intra-op threads:",
        "",
        table(["Model", *threads], sweep),
        "",
        f"{engine['cpu']}, {engine['os']}, {'on AC power' if power['on_ac'] else 'on battery'}, "
        f"ONNX Runtime {engine['versions']['onnxruntime']}. {engine['frames']:,} timed frames "
        f"after {engine['warmup']:,} warm-up frames, median of {engine['repeats']} repeats. "
        f"Budget: p95 under {engine['budget_p95_ms']:g} ms.",
    ])


def ledger(r: dict) -> str:
    runs = r["test_runs"]
    rows = [[
        run["kind"],
        str(run["run"]),
        run["time"][:16].replace("T", " "),
        f"`{run['commit'][:7]}`",
        f"`{run['config_sha256'][:12]}`",
        run["reason"] or "first run",
    ] for run in runs]
    return "\n".join([
        f"The held-out channels have **{len(runs)} logged test runs** "
        "([results/test_runs.jsonl](results/test_runs.jsonl)).",
        "",
        table(["Kind", "Run", "Time (UTC)", "Commit", "Config", "Reason"], rows),
    ])


def data_facts(r: dict) -> str:
    d = r["data_audit"]
    return (
        f"NASA SMAP and MSL telemetry: {d['labeled_channels']} labeled channels "
        f"({d['label_rows']} label rows), {d['events']} labeled events, "
        f"{d['train_frames']:,} train frames and {d['test_frames']:,} test frames."
    )


def limitations(r: dict) -> str:
    d, test = r["data_audit"], r["test_eval"]
    hybrid = test["variants"]["hybrid_fp32"]["all"]
    items = [
        "Upstream values were scaled to [-1, 1] with **test-set** minimum and maximum, so train "
        f"values can leave that range (largest: {num(d['train_abs_max']['value'], 2)}). This "
        "cannot be undone, and physical units are not available.",
        "SMAP/MSL labels are known to be debatable, and some events are trivially easy.",
        f"{d['flat_train_channels']} of {d['labeled_channels']} channels have flat training data.",
        f"{hybrid['channels']} test channels give wide confidence intervals.",
        "Every labeled channel has at least one event, so false-alarm rates come from nominal "
        "stretches of anomalous channels.",
        "Injected faults are simulations, not recorded attacks.",
        "Replay detection has blind spots: see the threat model above.",
        "Latency is measured on a laptop, not on flight or embedded hardware.",
        "A permanent shift in a channel's forecast-error level keeps the forecaster layer in "
        "alarm until the stream restarts, because errors above the limit never enter the "
        "threshold history. The alarm-duty cap limits this on dev only.",
    ]
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))


BUILDERS = {f.__name__: f for f in (
    data_facts, headline, ablation, versus_last_value, breakdown, fault_matrix, edge, ledger,
    limitations,
)}


def load(results: Path) -> dict:
    names = ("test_eval", "fault_campaign", "edge_bench", "data_audit")
    loaded = {n: json.loads((results / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    lines = (results / "test_runs.jsonl").read_text(encoding="utf-8").splitlines()
    loaded["test_runs"] = [json.loads(line) for line in lines]
    return loaded


def render(text: str, results: Path = RESULTS) -> str:
    """The text with every generated block rebuilt. A missing or unknown block is an error."""
    found = set(BLOCK.findall(text))
    if found != set(BUILDERS):
        raise ValueError(f"generated blocks differ: {sorted(found ^ set(BUILDERS))}")
    data = load(results)

    def build(match: re.Match) -> str:
        name = match[1]
        body = BUILDERS[name](data)
        return f"<!-- BEGIN GENERATED: {name} -->\n{body}\n<!-- END GENERATED: {name} -->"

    return BLOCK.sub(build, text)


if __name__ == "__main__":
    README.write_text(render(README.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
