"""Forecaster and full-engine latency on this machine (design §7). Run it alone.

    python -m telemetry_engine.bench.latency --scope model
    python -m telemetry_engine.bench.latency --scope engine   # needs the tuned config

Every model, thread count and repeat runs in its own fresh process, in shuffled order, because
Windows moves work between performance and efficiency cores.
"""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

from telemetry_engine.data.channels import Access, label_table, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import is_flat, load_scalers
from telemetry_engine.engine import Engine, build_profile
from telemetry_engine.eval.evaluate import load_tuned
from telemetry_engine.layers.guards import fit_guards
from telemetry_engine.layers.predictor import WINDOW, OrtPredictor
from telemetry_engine.types import Frame

BENCH_PATH = REPO_ROOT / "results" / "edge_bench.json"
EXPORT_PATH = REPO_ROOT / "results" / "onnx_export.json"
ARTIFACTS = REPO_ROOT / "artifacts"
SPACECRAFT = ("SMAP", "MSL")
PRECISIONS = ("fp32", "int8")
THREADS = (1, 2, 4, 8, 14)
REPEATS = 5
FRAMES = 10_000
WARMUP = 1_000
SEED = 20261228
BUDGET_P95_MS = 5.0  # full engine
OVERLAYS = {  # the Windows "power mode" setting, on top of the power scheme
    "00000000-0000-0000-0000-000000000000": "balanced",
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "best power efficiency",
    "ded574b5-45a0-4f42-8737-46345c09c238": "best performance",
}


def summarize(ns: np.ndarray) -> dict[str, float]:
    p50, p95, p99 = np.percentile(ns, [50, 95, 99]) / 1e6
    return {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99)}


def model_file(spacecraft: str, precision: str) -> Path:
    return ARTIFACTS / f"{spacecraft.lower()}_{precision}.onnx"


def _longest_train(spacecraft: str) -> tuple[np.ndarray, np.ndarray]:
    """Scaled values and commands of the longest train stream, to feed real windows."""
    chans = [
        load_channel(c, Access.TRAIN)
        for c, labels in sorted(label_table().items())
        if labels.spacecraft == spacecraft
    ]
    chan = max(chans, key=lambda c: len(c.train))
    values = load_scalers()[chan.chan_id].transform(chan.train).astype(np.float32)
    return values, chan.train_cmd.astype(np.float32)


def _child(spacecraft: str, precision: str, threads: int, frames: int, warmup: int) -> dict:
    """One configuration in this process: predict() timed frame by frame."""
    values, cmds = _longest_train(spacecraft)
    process = psutil.Process()
    before = process.memory_info().rss
    predictor = OrtPredictor(model_file(spacecraft, precision), intra_threads=threads)
    ns = np.zeros(warmup + frames, dtype=np.int64)
    span = len(values) - WINDOW
    for i in range(warmup + frames):
        t = WINDOW + i % span
        window, commands = values[t - WINDOW : t], cmds[t - WINDOW + 1 : t + 1]
        started = time.perf_counter_ns()
        predictor.predict(window, commands)
        ns[i] = time.perf_counter_ns() - started
    after = process.memory_info().rss
    memory = {"rss_mb": after / 2**20, "rss_added_mb": (after - before) / 2**20}
    return summarize(ns[warmup:]) | memory


def busiest_channel(spacecraft: str):
    """The longest train stream on which every guard that costs time is eligible."""
    scalers = load_scalers()
    chans = []
    for chan_id, labels in sorted(label_table().items()):
        if labels.spacecraft != spacecraft:
            continue
        chan = load_channel(chan_id, Access.TRAIN)
        eligible = fit_guards(chan.train, chan.train_cmd, scalers[chan_id]).eligible
        if eligible["replay"] and not is_flat(chan.train):
            chans.append(chan)
    return max(chans, key=lambda c: len(c.train))


def _child_engine(spacecraft: str, precision: str, threads: int, frames: int, warmup: int) -> dict:
    """One tuned hybrid engine in this process: step() timed frame by frame."""
    chan = busiest_channel(spacecraft)
    config = load_tuned()[0][f"hybrid_{precision}"]
    process = psutil.Process()
    before = process.memory_info().rss
    path = model_file(spacecraft, precision)
    engine = Engine(
        build_profile(chan.chan_id, path), config, OrtPredictor(path, intra_threads=threads)
    )
    n = len(chan.train)
    ns = np.zeros(warmup + frames, dtype=np.int64)
    for i in range(warmup + frames):  # the train stream, repeated with rising sequence numbers
        frame = Frame(i, float(chan.train[i % n]), chan.train_cmd[i % n])
        started = time.perf_counter_ns()
        engine.step(frame)
        ns[i] = time.perf_counter_ns() - started
    after = process.memory_info().rss
    memory = {"rss_mb": after / 2**20, "rss_added_mb": (after - before) / 2**20}
    facts = {
        "channel": chan.chan_id,
        "layers": list(config.layers),
        "state_bytes": engine.state_bytes,
    }
    return summarize(ns[warmup:]) | memory | facts


def _spawn(job: tuple[str, str, int, int], frames: int, warmup: int, scope: str) -> dict:
    spacecraft, precision, threads, _ = job
    command = [sys.executable, "-m", "telemetry_engine.bench.latency", "--child"]
    command += [scope, spacecraft, precision, str(threads), str(frames), str(warmup)]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def _windows_value(key: str, name: str) -> str | None:
    if os.name != "nt":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return str(winreg.QueryValueEx(handle, name)[0]).strip()
    except OSError:
        return None


def power_state() -> dict:
    battery = psutil.sensors_battery()
    state = {
        "on_ac": True if battery is None else bool(battery.power_plugged),
        "battery_percent": None if battery is None else battery.percent,
        "scheme": None,
        "mode": None,
    }
    if os.name == "nt":
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
        if "(" in out.stdout:
            state["scheme"] = out.stdout.rsplit("(", 1)[1].split(")")[0]
        overlay = _windows_value(
            r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
            "ActiveOverlayAcPowerScheme",
        )
        state["mode"] = OVERLAYS.get(overlay, overlay)
    return state


def environment() -> dict:
    cpu = _windows_value(
        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString"
    )
    return {
        "cpu": cpu or platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "os": platform.platform(),
        "power": power_state(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
        },
    }


def _across(repeats: list[dict]) -> dict:
    """Median and range over the repeats of one configuration."""
    keys = ("p50_ms", "p95_ms", "p99_ms")
    return {
        "median": {k: float(np.median([r[k] for r in repeats])) for k in keys},
        "range": {k: [min(r[k] for r in repeats), max(r[k] for r in repeats)] for k in keys},
        "rss_mb": float(np.median([r["rss_mb"] for r in repeats])),
        "rss_added_mb": float(np.median([r["rss_added_mb"] for r in repeats])),
        "repeats": repeats,
    }


def _measure(
    scope: str,
    frames: int,
    warmup: int,
    threads: tuple[int, ...],
    spacecraft: tuple[str, ...],
) -> dict[tuple[str, str, int], list[dict]]:
    """Every configuration REPEATS times, each in a fresh process, in shuffled order."""
    configs = [(s, p, t) for s in spacecraft for p in PRECISIONS for t in threads]
    jobs = [(*config, r) for config in configs for r in range(REPEATS)]
    random.Random(SEED).shuffle(jobs)
    results: dict[tuple[str, str, int], list[dict]] = {}
    for n, job in enumerate(jobs, 1):
        results.setdefault(job[:3], []).append(_spawn(job, frames, warmup, scope))
        print(f"{n}/{len(jobs)} {job[0]} {job[1]} threads={job[2]}", flush=True)
    return results


def _write(path: Path, section: str, report: dict) -> dict:
    """Replace one section of the result file and keep the other."""
    doc = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    doc[section] = report
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return doc


def run_model(
    path: Path = BENCH_PATH,
    frames: int = FRAMES,
    warmup: int = WARMUP,
    threads: tuple[int, ...] = THREADS,
    spacecraft: tuple[str, ...] = SPACECRAFT,
) -> dict:
    env = environment()
    results = _measure("model", frames, warmup, threads, spacecraft)
    models = {
        s.lower(): {
            p: {
                "file_kb": model_file(s, p).stat().st_size / 1024,
                "threads": {str(t): _across(results[s, p, t]) for t in threads},
            }
            for p in PRECISIONS
        }
        for s in spacecraft
    }
    report = env | {
        "timed": "OrtPredictor.predict: building the input window plus one inference",
        "frames": frames,
        "warmup": warmup,
        "repeats": REPEATS,
        "seed": SEED,
        "models": models,
    }
    if EXPORT_PATH.is_file():
        report["export"] = json.loads(EXPORT_PATH.read_text("utf-8"))
    return _write(path, "model", report)


def run_engine(
    path: Path = BENCH_PATH,
    frames: int = FRAMES,
    warmup: int = WARMUP,
    threads: tuple[int, ...] = THREADS,
    spacecraft: tuple[str, ...] = SPACECRAFT,
) -> dict:
    env = environment()
    configs = load_tuned()[0]
    results = _measure("engine", frames, warmup, threads, spacecraft)
    models = {}
    for s in spacecraft:
        models[s.lower()] = {}
        for p in PRECISIONS:
            first = results[s, p, threads[0]][0]
            models[s.lower()][p] = {
                "channel": first["channel"],
                "layers": first["layers"],
                "state_bytes": first["state_bytes"],
                "config_sha256": configs[f"hybrid_{p}"].sha256(),
                "threads": {str(t): _across(results[s, p, t]) for t in threads},
            }
    worst = max(
        row["threads"]["1" if 1 in threads else str(threads[0])]["median"]["p95_ms"]
        for craft in models.values()
        for row in craft.values()
    )
    report = env | {
        "timed": "Engine.step of the tuned hybrid: all layers, one ONNX inference per frame",
        "frames": frames,
        "warmup": warmup,
        "repeats": REPEATS,
        "seed": SEED,
        "budget_p95_ms": BUDGET_P95_MS,
        "worst_p95_ms_one_thread": worst,
        "within_budget": worst < BUDGET_P95_MS,
        "models": models,
    }
    return _write(path, "engine", report)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scope", choices=("model", "engine"))
    parser.add_argument("--child", nargs=6, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        scope, spacecraft, precision, threads, frames, warmup = args.child
        child = _child if scope == "model" else _child_engine
        print(json.dumps(child(spacecraft, precision, int(threads), int(frames), int(warmup))))
    elif args.scope:
        if not power_state()["on_ac"]:
            raise SystemExit("on battery: connect mains power before benchmarking")
        (run_model if args.scope == "model" else run_engine)()
        print(f"wrote {BENCH_PATH}")
    else:
        parser.error("--scope is required")


if __name__ == "__main__":
    main()
