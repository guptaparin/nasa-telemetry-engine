"""The fault and spoofing campaign on the held-out channels (design §6). It is meant to run once.

    python -m telemetry_engine.faults.campaign --dry-run   # rehearsal on dev channels, no log
    python -m telemetry_engine.faults.campaign             # the 57 test channels, logged
    python -m telemetry_engine.faults.campaign --rerun-reason "..."

Each fault is injected into a label-free stretch of real telemetry. The served hybrid engine
and the static baseline both run on the clean and the injected copy, with their committed
settings. A fault counts as detected only where the clean copy is silent.
"""

import argparse
import hashlib
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from telemetry_engine.baseline import StaticBaseline
from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import is_flat
from telemetry_engine.data.split import load_split
from telemetry_engine.engine import build_profile
from telemetry_engine.eval.evaluate import (
    TUNED_PATH,
    load_tuned,
    model_path,
    predictions,
    run_variant,
)
from telemetry_engine.eval.ledger import LEDGER_PATH, Ledger
from telemetry_engine.eval.metrics import RESAMPLES, bootstrap_ci, to_events
from telemetry_engine.eval.run_test import _require_committed, _write, config_sha256
from telemetry_engine.faults.inject import (
    DURATION,
    SEED,
    SEVERITIES,
    Mode,
    inject_array,
    is_noop,
)
from telemetry_engine.types import Interval

RESULT_PATH = REPO_ROOT / "results" / "fault_campaign.json"
WORKERS = 6
TRIM = 25  # frames kept clear of every labeled event
MAX_SITE = 3000
BEFORE = 384  # frames that precede a fault, at least
AFTER = 100
ONSETS = 3
SYSTEMS = ("hybrid", "static")


def find_site(n_test: int, events: list[Interval]) -> Interval:
    """The longest label-free run, trimmed where it meets a label, capped at 3,000 frames."""
    runs, start = [], 0
    for event in sorted(events, key=lambda e: e.start):
        runs.append(Interval(start, event.start - 1 - TRIM))
        start = event.end + 1 + TRIM
    runs.append(Interval(start, n_test - 1))
    best = max(runs, key=lambda r: r.length)
    return Interval(best.start, min(best.end, best.start + MAX_SITE - 1))


def paired_detection(
    clean: np.ndarray, fault: np.ndarray, onset: int, duration: int
) -> int | None:
    """Frames from onset to the first alarm during the fault where the clean copy is silent."""
    window = slice(onset, onset + duration)
    new = np.flatnonzero(np.asarray(fault)[window] & ~np.asarray(clean)[window])
    return int(new[0]) if len(new) else None


def _seed(*parts) -> list[int]:
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return [SEED, int.from_bytes(digest[:8], "little")]


def pick_onsets(n_site: int, chan_id: str, mode: Mode, severity: float) -> list[int]:
    """Three onsets, in frames from the start of the site."""
    last = n_site - DURATION - AFTER
    if last < BEFORE:
        raise ValueError(f"{chan_id}: a site of {n_site} frames is too short")
    rng = np.random.default_rng(_seed("onset", chan_id, mode.value, severity))
    return [int(t) for t in rng.integers(BEFORE, last + 1, ONSETS)]


def run_channel(job: tuple[str, dict[str, EngineConfig], str, Access]) -> dict:
    """Every fault on one channel, for the served hybrid engine and the static baseline."""
    chan_id, configs, served, access = job
    data = load_channel(chan_id, access)
    profile = build_profile(chan_id, model_path(data.spacecraft, served))
    scaler = profile.scaler
    hybrid, static = configs[f"hybrid_{served}"], configs["static"]
    limits = StaticBaseline(profile, static.margins["static"]).limits

    site = find_site(len(data.test), data.events)
    values = data.test[site.start : site.end + 1]
    cmds = data.test_cmd[site.start : site.end + 1]

    def alarms(xs: np.ndarray) -> dict[str, np.ndarray]:
        scaled = scaler.transform(xs).astype(np.float32)
        preds = predictions(served, data.spacecraft, scaled, cmds[: len(xs)])
        return {
            "hybrid": run_variant(hybrid, profile, xs, cmds[: len(xs)], preds)[0],
            "static": run_variant(static, profile, xs, cmds[: len(xs)], None)[0],
        }

    clean = alarms(values)
    trials = []
    for mode, levels in SEVERITIES.items():
        for severity in levels:
            for k, onset in enumerate(pick_onsets(len(values), chan_id, mode, severity)):
                end = onset + DURATION
                injected = inject_array(
                    values[:end],  # nothing after the fault can change a detection
                    onset,
                    mode,
                    severity,
                    scale=scaler.scale,
                    static_limits=limits,
                    seed=_seed("fault", chan_id, mode.value, severity, k),
                )
                faulty = alarms(injected)
                trials.append(
                    {
                        "mode": mode.value,
                        "severity": severity,
                        "onset": site.start + onset,
                        "noop": is_noop(values[onset:end], injected[onset:end], scaler.scale),
                        "systems": {
                            name: {
                                "frames_to_detect": paired_detection(
                                    clean[name][:end], faulty[name], onset, DURATION
                                ),
                                "clean_alarm_share": float(clean[name][onset:end].mean()),
                            }
                            for name in SYSTEMS
                        },
                    }
                )
    return {
        "channel": chan_id,
        "spacecraft": data.spacecraft,
        "flat": is_flat(data.train),
        "replay_eligible": bool(
            "replay" in hybrid.margins and profile.guards.eligible.get("replay")
        ),
        "site": [site.start, site.end],
        "clean": {
            name: {
                "frames": len(values),
                "alarm_events": len(to_events(clean[name])),
                "alarm_frames": int(clean[name].sum()),
            }
            for name in SYSTEMS
        },
        "trials": trials,
    }


def _rate(channels: list[list]) -> float | None:
    """Share of detected trials, pooled over channels; None without a trial."""
    found = [d for channel in channels for d in channel]
    return sum(d is not None for d in found) / len(found) if found else None


def _difference(pairs: list[tuple[list, list]]) -> float | None:
    hybrid, static = _rate([a for a, _ in pairs]), _rate([b for _, b in pairs])
    return None if hybrid is None else hybrid - static


def _group(channels: list[list]) -> dict:
    return {"scored": sum(map(len, channels)), "rate": _rate(channels)}


def _cell(results: list[dict], mode: str, severity: float) -> dict:
    picked = [
        [t for t in r["trials"] if t["mode"] == mode and t["severity"] == severity]
        for r in results
    ]
    scored = [[t for t in trials if not t["noop"]] for trials in picked]
    total = sum(map(len, picked))
    cell = {
        "mode": mode,
        "severity": severity,
        "trials": total,
        "noop": total - sum(map(len, scored)),
        "scored": sum(map(len, scored)),
    }
    delays = {
        name: [[t["systems"][name]["frames_to_detect"] for t in trials] for trials in scored]
        for name in SYSTEMS
    }
    for name in SYSTEMS:
        found = [d for channel in delays[name] for d in channel if d is not None]
        shares = [t["systems"][name]["clean_alarm_share"] for trials in scored for t in trials]
        row = {
            "detected": len(found),
            "rate": _rate(delays[name]),
            "rate_ci95": bootstrap_ci(delays[name], _rate),
            "delay_median": float(np.median(found)) if found else None,
            "delay_p90": float(np.percentile(found, 90)) if found else None,
            # how much of the fault the clean copy was already alarming on, so it cannot count
            "clean_alarm_share": float(np.mean(shares)) if shares else None,
        }
        groups = {"flat": lambda r: r["flat"], "non_flat": lambda r: not r["flat"]}
        if mode == Mode.REPLAY.value:
            groups["replay_eligible"] = lambda r: r["replay_eligible"]
            groups["replay_ineligible"] = lambda r: not r["replay_eligible"]
        for label, belongs in groups.items():
            row[label] = _group(
                [d for r, d in zip(results, delays[name], strict=True) if belongs(r)]
            )
        cell[name] = row
    pairs = list(zip(delays["hybrid"], delays["static"], strict=True))
    cell["hybrid_minus_static"] = {
        "difference": _difference(pairs),
        "ci95": bootstrap_ci(pairs, _difference),
    }
    return cell


def _false_alarms(results: list[dict], name: str) -> dict:
    """From the clean copies, which hold no labeled event, so every alarm event is false."""
    rows = [r["clean"][name] for r in results]

    def per_1000(picked: list[dict]) -> float:
        return 1000 * sum(c["alarm_events"] for c in picked) / sum(c["frames"] for c in picked)

    frames = sum(c["frames"] for c in rows)
    return {
        "frames": frames,
        "alarm_events": sum(c["alarm_events"] for c in rows),
        "fa_per_1000": per_1000(rows),
        "fa_per_1000_ci95": bootstrap_ci(rows, per_1000),
        "duty": sum(c["alarm_frames"] for c in rows) / frames,
    }


def build_report(results: list[dict]) -> dict:
    return {
        "intervals": {"method": "bootstrap over channels", "resamples": RESAMPLES, "seed": SEED},
        "channels": [r["channel"] for r in results],
        "replay_guard": {
            "eligible": sum(r["replay_eligible"] for r in results),
            "channels": len(results),
        },
        "false_alarms": {name: _false_alarms(results, name) for name in SYSTEMS},
        "cells": [
            _cell(results, mode.value, severity)
            for mode, levels in SEVERITIES.items()
            for severity in levels
        ],
        "per_channel": results,
    }


def _print_table(report: dict) -> None:
    def show(rate: float | None) -> str:
        return "  -  " if rate is None else f"{rate:.3f}"

    for cell in report["cells"]:
        print(
            f"{cell['mode']:12} {cell['severity']:5} scored={cell['scored']:3} "
            f"noop={cell['noop']:3} hybrid={show(cell['hybrid']['rate'])} "
            f"static={show(cell['static']['rate'])}"
        )
    for name, row in report["false_alarms"].items():
        print(f"{name}: {row['fa_per_1000']:.3f} false alarms per 1,000, duty {row['duty']:.4f}")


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
        entry = Ledger(LEDGER_PATH).authorize("campaign", config_sha256(), args.rerun_reason)

    jobs = [(c, configs, served, access) for c in channels]
    if len(jobs) == 1:
        results = [run_channel(jobs[0])]
    else:
        with ProcessPoolExecutor(min(WORKERS, len(jobs))) as pool:
            results = list(pool.map(run_channel, jobs))
    print(f"ran {len(results)} channels ({time.perf_counter() - started:.0f} s)", flush=True)

    head = {
        "dry_run": args.dry_run,
        "run": entry,
        "test_runs": [] if args.dry_run else Ledger(LEDGER_PATH).runs("campaign"),
        "served_model": served,
        "config_sha256": config_sha256(),
        "protocol": {
            "duration": DURATION,
            "trim": TRIM,
            "max_site": MAX_SITE,
            "frames_before_at_least": BEFORE,
            "frames_after_at_least": AFTER,
            "onsets_per_cell": ONSETS,
            "seed": SEED,
        },
    }
    report = head | build_report(results)
    if args.dry_run:
        out = Path(tempfile.mkdtemp(prefix="dry_run_")) / "fault_campaign.json"
    else:
        out = RESULT_PATH
    _write(out, report)
    _print_table(report)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
