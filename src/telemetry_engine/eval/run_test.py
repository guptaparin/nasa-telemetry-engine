"""The held-out test evaluation (design §4). It is meant to run once.

    python -m telemetry_engine.eval.run_test --dry-run   # rehearsal on dev channels, logs nothing
    python -m telemetry_engine.eval.run_test             # the 57 test channels, logged
    python -m telemetry_engine.eval.run_test --rerun-reason "..."

Every variant runs through the same Engine as the live API, with its committed configuration.
Nothing here changes a setting.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import is_flat, load_scalers
from telemetry_engine.data.split import load_split
from telemetry_engine.engine import build_profile
from telemetry_engine.eval.evaluate import (
    ARTIFACTS,
    TUNED_PATH,
    VARIANTS,
    load_tuned,
    model_path,
    predictions,
    run_variant,
)
from telemetry_engine.eval.ledger import LEDGER_PATH, Ledger
from telemetry_engine.eval.metrics import (
    RESAMPLES,
    SEED,
    aggregate,
    bootstrap_ci,
    pa_f1_legacy,
    score_channel,
)
from telemetry_engine.eval.tune import DUTY_CAP, FA_BUDGET, TUNING_PATH

RESULT_PATH = REPO_ROOT / "results" / "test_eval.json"
PROVENANCE_PATH = REPO_ROOT / "results" / "provenance.json"
WORKERS = 6
ALWAYS_ON = 0.5  # share of a channel's nominal frames in alarm
INTERVAL_KEYS = (
    "event_recall",
    "event_precision",
    "event_f1",
    "range_f1",
    "pr_auc",
    "delay_median",
    "fa_per_1000",
    "duty",
)
PAIRED_KEYS = ("event_recall", "event_f1", "range_f1", "pr_auc", "fa_per_1000", "duty")


def evaluate_channel(job: tuple[str, dict[str, EngineConfig], Access]) -> dict:
    """All eight variants over one channel's test stream."""
    chan_id, configs, access = job
    data = load_channel(chan_id, access)
    scaled = load_scalers()[chan_id].transform(data.test).astype(np.float32)
    preds: dict[str, np.ndarray] = {}
    scores = {}
    for name, config in configs.items():
        predictor = VARIANTS[name][1]
        profile = build_profile(chan_id, model_path(data.spacecraft, predictor))
        if "l3" in config.layers and predictor not in preds:
            preds[predictor] = predictions(predictor, data.spacecraft, scaled, data.test_cmd)
        alarm, fused = run_variant(
            config, profile, data.test, data.test_cmd, preds.get(predictor)
        )
        scores[name] = score_channel(alarm, fused, data.events)
    return {
        "channel": chan_id,
        "spacecraft": data.spacecraft,
        "flat": is_flat(data.train),
        "classes": data.classes,
        "scores": scores,
    }


def _with_intervals(scores: list) -> dict:
    metrics = aggregate(scores)
    metrics["ci95"] = {
        key: bootstrap_ci(scores, lambda s, key=key: aggregate(s)[key]) for key in INTERVAL_KEYS
    }
    return metrics


def _by_class(results: list[dict], name: str, kind: str) -> dict:
    """Recall and delay over the events of one label class. False alarms have no class."""
    per_channel = [
        [d for d, k in zip(r["scores"][name].event_delays, r["classes"], strict=True) if k == kind]
        for r in results
    ]
    delays = [d for channel in per_channel for d in channel if d is not None]
    events = sum(map(len, per_channel))

    def recall(channels: list[list]) -> float | None:
        flat = [d for channel in channels for d in channel]
        return sum(d is not None for d in flat) / len(flat) if flat else None

    return {
        "events": events,
        "detected": len(delays),
        "recall": recall(per_channel),
        "recall_ci95": bootstrap_ci(per_channel, recall),
        "delay_median": float(np.median(delays)) if delays else None,
        "delay_p90": float(np.percentile(delays, 90)) if delays else None,
    }


def _variant(results: list[dict], name: str, groups: dict[str, list[int]]) -> dict:
    scores = [r["scores"][name] for r in results]
    overall = _with_intervals(scores)
    stuck = [
        r for r in results if r["scores"][name].duty > ALWAYS_ON
    ]
    return {
        "all": overall,
        "breakdown": {
            label: _with_intervals([scores[i] for i in picked])
            for label, picked in groups.items()
            if picked
        },
        "by_class": {kind: _by_class(results, name, kind) for kind in ("point", "contextual")},
        "budget_held": {
            "fa_per_1000": overall["fa_per_1000"] <= FA_BUDGET,
            "duty": overall["duty"] <= DUTY_CAP,
        },
        "always_on_channels": [r["channel"] for r in stuck],
        "events_in_always_on_channels": sum(r["scores"][name].tp for r in stuck),
        "per_channel": {
            r["channel"]: {
                key: getattr(r["scores"][name], key)
                for key in ("tp", "fn", "fp", "nominal", "alarm_nominal")
            }
            | {"ap": None if np.isnan(r["scores"][name].ap) else r["scores"][name].ap}
            for r in results
        },
    }


def _paired(results: list[dict], name: str, against: str) -> dict:
    """name minus against, with both scored on the same resampled channels."""
    pairs = [(r["scores"][name], r["scores"][against]) for r in results]

    def difference(key: str):
        def fn(picked: list) -> float:
            a, b = zip(*picked, strict=True)
            return aggregate(a)[key] - aggregate(b)[key]

        return fn

    return {
        key: {
            "difference": difference(key)(pairs),
            "ci95": list(bootstrap_ci(pairs, difference(key))),
        }
        for key in PAIRED_KEYS
    }


def build_report(results: list[dict]) -> dict:
    groups = {
        "SMAP": [i for i, r in enumerate(results) if r["spacecraft"] == "SMAP"],
        "MSL": [i for i, r in enumerate(results) if r["spacecraft"] == "MSL"],
        "flat": [i for i, r in enumerate(results) if r["flat"]],
        "non_flat": [i for i, r in enumerate(results) if not r["flat"]],
    }
    return {
        "budget": {"fa_per_1000": FA_BUDGET, "duty": DUTY_CAP},
        "intervals": {"method": "bootstrap over channels", "resamples": RESAMPLES, "seed": SEED},
        "channels": [r["channel"] for r in results],
        "variants": {name: _variant(results, name, groups) for name in VARIANTS},
        "versus_last_value": {
            name: _paired(results, name, "last_value") for name in ("l3_fp32", "l3_int8")
        },
        "footnote_legacy_pa_f1": {
            "note": "Point-adjusted F1: legacy, inflated; do not compare.",
            "values": {
                name: pa_f1_legacy([r["scores"][name] for r in results]) for name in VARIANTS
            },
        },
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def config_sha256() -> str:
    """Hash of the tuned configuration's content, whatever its line endings."""
    doc = json.loads(TUNED_PATH.read_text("utf-8"))
    return _sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode())


def provenance(entry: dict) -> dict:
    files = sorted(ARTIFACTS.glob("*.onnx")) + [
        ARTIFACTS / "scalers.json",
        ARTIFACTS / "guards.json",
        TUNED_PATH,
        TUNING_PATH,
        REPO_ROOT / "data" / "split.json",
        REPO_ROOT / "data" / "manifest.json",
    ]
    hashes = {}
    for path in files:
        data = path.read_bytes()
        if path.suffix == ".json":
            data = data.replace(b"\r\n", b"\n")
        hashes[path.relative_to(REPO_ROOT).as_posix()] = _sha256(data)
    return {
        "test_run": entry,
        "files_sha256": hashes,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
        },
        "cpu": platform.processor(),
        "os": platform.platform(),
    }


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    text = json.dumps(doc, indent=1, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _require_committed(path: Path) -> None:
    done = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--error-unmatch", str(path)],
        capture_output=True,
    )
    if done.returncode:
        raise SystemExit(f"{path.name} is not committed")


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="dev channels; log nothing")
    parser.add_argument("--rerun-reason")
    args = parser.parse_args(argv)

    configs, served = load_tuned()
    if served is None:
        raise SystemExit("no served model yet: benchmark the engine, then run eval.tune --serve")
    started = time.perf_counter()
    split = load_split()
    if args.dry_run:
        channels, access, entry = split.dev, Access.DEV, None
    else:
        _require_committed(TUNED_PATH)
        channels, access = split.test, Access.FINAL_EVAL
        entry = Ledger(LEDGER_PATH).authorize("eval", config_sha256(), args.rerun_reason)

    with ProcessPoolExecutor(min(WORKERS, len(channels))) as pool:
        results = list(pool.map(evaluate_channel, [(c, configs, access) for c in channels]))
    print(f"scored {len(results)} channels ({time.perf_counter() - started:.0f} s)", flush=True)

    head = {
        "dry_run": args.dry_run,
        "run": entry,
        "test_runs": [] if args.dry_run else Ledger(LEDGER_PATH).runs("eval"),
        "served_model": served,
        "config_sha256": config_sha256(),
    }
    report = head | build_report(results)
    if args.dry_run:
        out = Path(tempfile.mkdtemp(prefix="dry_run_")) / "test_eval.json"
        _write(out, report)
    else:
        out = RESULT_PATH
        _write(out, report)
        _write(PROVENANCE_PATH, provenance(entry))
    _print_table(report)
    print(f"wrote {out}")
    return out


def _print_table(report: dict) -> None:
    for name, row in report["variants"].items():
        m = row["all"]
        print(
            f"{name:12} recall={m['event_recall']:.3f} f1={m['event_f1']:.3f} "
            f"range_f1={m['range_f1']:.3f} pr_auc={m['pr_auc']:.3f} "
            f"fa={m['fa_per_1000']:.3f} duty={m['duty']:.4f}"
        )


if __name__ == "__main__":
    main()
