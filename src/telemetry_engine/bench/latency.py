"""Forecaster latency on this machine (design §7). Run it alone.

    python -m telemetry_engine.bench.latency --scope model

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
from telemetry_engine.data.scaling import load_scalers
from telemetry_engine.layers.predictor import WINDOW, OrtPredictor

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


def _spawn(job: tuple[str, str, int, int], frames: int, warmup: int) -> dict:
    spacecraft, precision, threads, _ = job
    command = [sys.executable, "-m", "telemetry_engine.bench.latency", "--child"]
    command += [spacecraft, precision, str(threads), str(frames), str(warmup)]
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


def run_model(
    path: Path = BENCH_PATH,
    frames: int = FRAMES,
    warmup: int = WARMUP,
    threads: tuple[int, ...] = THREADS,
    spacecraft: tuple[str, ...] = SPACECRAFT,
) -> dict:
    env = environment()
    configs = [(s, p, t) for s in spacecraft for p in PRECISIONS for t in threads]
    jobs = [(*config, r) for config in configs for r in range(REPEATS)]
    random.Random(SEED).shuffle(jobs)
    results: dict[tuple[str, str, int], list[dict]] = {}
    for n, job in enumerate(jobs, 1):
        results.setdefault(job[:3], []).append(_spawn(job, frames, warmup))
        print(f"{n}/{len(jobs)} {job[0]} {job[1]} threads={job[2]}", flush=True)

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
    doc = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    doc["model"] = report
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    return doc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scope", choices=("model", "engine"))
    parser.add_argument("--child", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        spacecraft, precision, threads, frames, warmup = args.child
        print(json.dumps(_child(spacecraft, precision, int(threads), int(frames), int(warmup))))
    elif args.scope == "model":
        if not power_state()["on_ac"]:
            raise SystemExit("on battery: connect mains power before benchmarking")
        run_model()
        print(f"wrote {BENCH_PATH}")
    elif args.scope == "engine":
        raise SystemExit("--scope engine needs the forecaster inside the engine (plan Task 4.3)")
    else:
        parser.error("--scope is required")


if __name__ == "__main__":
    main()
