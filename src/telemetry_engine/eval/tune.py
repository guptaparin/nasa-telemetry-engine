"""Tune all eight variants on the 24 dev channels (design §4.5, §5.1, §5.6). Nothing else is read.

    python -m telemetry_engine.eval.tune           # margins and thresholds
    python -m telemetry_engine.eval.tune --serve   # pick the served model, after the engine bench

L1 margins are fixed first. L2 and L3 are searched alone, then the best 10 of each are combined.
The winner has the highest event recall within the budget; ties go to fewer false alarms, then
lower delay, then the higher limits (the grids list those first).
"""

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from telemetry_engine.baseline import StaticBaseline
from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, labeled_channels, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import load_scalers
from telemetry_engine.data.split import load_split
from telemetry_engine.engine import ChannelProfile, build_profile
from telemetry_engine.eval.evaluate import (
    ARTIFACTS,
    PREDICTORS,
    TUNED_PATH,
    VARIANTS,
    debounce,
    model_path,
    predictions,
    run_variant,
)
from telemetry_engine.eval.metrics import aggregate, score_channel
from telemetry_engine.layers.guards import Guards, fit_guards
from telemetry_engine.layers.replay import ReplayGuard
from telemetry_engine.layers.statistical import Statistical
from telemetry_engine.layers.threshold import DynamicThreshold
from telemetry_engine.types import Frame

FA_BUDGET = 1.0  # false-alarm events per 1,000 nominal steps
DUTY_CAP = 0.07  # 0.05 until dev tuning; see design 4.4
GUARD_BUDGET = 0.1
MARGINS = (1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
GUARDS = ("bounds", "flatline", "slew", "command", "replay")
EWMA = (0.02, 0.1)
LIMITS = (128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3)
ALPHA = (0.1, 0.3)
HISTORY = (2048, 1024, 512)
Z_FLOOR = (12, 10, 8, 6, 4, 3)
EPS_MIN = (4, 2, 1, 0.5)
DEBOUNCE = (5, 3, 1)
TOP = 10
WORKERS = 6

TUNING_PATH = REPO_ROOT / "results" / "dev_tuning.json"
GUARDS_PATH = ARTIFACTS / "guards.json"
BENCH_PATH = REPO_ROOT / "results" / "edge_bench.json"


@dataclass(frozen=True)
class Candidate:
    recall: float
    fa: float
    duty: float
    delay: float = float("inf")  # median over detected events
    params: object = None


def _rank(c: Candidate) -> tuple[float, float, float]:
    return (-c.recall, c.fa, c.delay)


def feasible(c: Candidate) -> bool:
    return c.fa <= FA_BUDGET and c.duty <= DUTY_CAP


def select(cands: list[Candidate]) -> Candidate | None:
    return min(filter(feasible, cands), key=_rank, default=None)


def top_params(cands: list[Candidate], n: int) -> list:
    """params are (setting, debounce); the n best distinct settings within the budget."""
    ranked = sorted(filter(feasible, cands), key=_rank)
    return list(dict.fromkeys(c.params[0] for c in ranked))[:n]


def guard_margins(costs: dict[str, dict[float, float]]) -> dict[str, float]:
    """Per guard the smallest margin costing at most 0.1 false alarms per 1,000 steps."""
    out = {}
    for guard, by_margin in costs.items():
        affordable = [m for m, fa in by_margin.items() if fa <= GUARD_BUDGET]
        if affordable:
            out[guard] = min(affordable)
    return out


def l2_grid() -> list[tuple]:
    """(ewma, level_limit, roll_limit)"""
    return list(product(EWMA, LIMITS, LIMITS))


def l3_grid() -> list[tuple]:
    """(alpha, history, z_floor, eps_min)"""
    return list(product(ALPHA, HISTORY, Z_FLOOR, EPS_MIN))


def l2_config(params: tuple) -> dict:
    return dict(zip(("ewma", "level_limit", "roll_limit"), params, strict=True))


def l3_config(params: tuple) -> dict:
    return dict(zip(("alpha", "history", "z_floor", "eps_min"), params, strict=True))


def choose_served(recall: dict[str, float], p95: dict[str, float]) -> str:
    """Design §7: the lower p95 among the models that lose no dev recall."""
    best = max(recall.values())
    return min((m for m in recall if recall[m] == best), key=p95.__getitem__)


# ---- per-channel work (runs in worker processes) --------------------------------------------


class _Channel:
    """One dev channel with its layer scores."""

    def __init__(self, chan_id: str):
        self.data = load_channel(chan_id, Access.DEV)
        self.scaler = load_scalers()[chan_id]
        self.guards = fit_guards(self.data.train, self.data.train_cmd, self.scaler)
        self.scaled = self.scaler.transform(self.data.test).astype(np.float32)
        self.n = len(self.data.test)

    def score(self, alarm: np.ndarray, fused: np.ndarray):
        return score_channel(alarm, fused, self.data.events)

    def guard(self, name: str, margin: float) -> np.ndarray:
        data = self.data
        if name == "replay":
            eligible = self.guards.eligible["replay"]
            replay = ReplayGuard(
                self.guards.natural_replay_run, self.scaler.scale, margin, eligible
            )
            return np.array([replay.update(float(x)) for x in data.test])
        guards = Guards(self.guards, self.scaler, {name: margin})
        frames = (Frame(i, float(x), data.test_cmd[i]) for i, x in enumerate(data.test))
        return np.array([guards.update(f)[name] for f in frames])

    def static(self, margin: float) -> np.ndarray:
        data = self.data
        profile = ChannelProfile(
            data.chan_id, data.spacecraft, self.scaler, self.guards, np.zeros(0)
        )
        baseline = StaticBaseline(profile, margin)
        steps = (
            baseline.step(Frame(i, float(x), self.data.test_cmd[i]))
            for i, x in enumerate(self.data.test)
        )
        return np.array([v.fused for v in steps])

    def l2(self, grid: list[tuple]) -> dict[tuple, np.ndarray]:
        """Score per setting. Each component is computed once and divided by its limit."""
        parts: dict = {}

        def component(ewma: float, level: float, roll: float) -> np.ndarray:
            layer = Statistical(self.scaler, ewma, level, roll)
            return np.array([layer.update(float(x)) for x in self.data.test])

        out = {}
        for ewma, level, roll in grid:
            if ewma not in parts:
                parts[ewma] = component(ewma, 1.0, np.inf)
            if "roll" not in parts:
                # no level part with an infinite level limit; independent of the EWMA weight
                parts["roll"] = component(ewma, np.inf, 1.0)
            out[ewma, level, roll] = np.maximum(parts[ewma] / level, parts["roll"] / roll)
        return out

    def residuals(self, predictor: str) -> tuple[np.ndarray, np.ndarray]:
        """(absolute errors from frame 128 on, the errors that seed the history)."""
        data = self.data
        preds = predictions(predictor, data.spacecraft, self.scaled, data.test_cmd)
        seeds = build_profile(data.chan_id, model_path(data.spacecraft, predictor)).seed_errors
        return np.abs(self.scaled[128:] - preds[128:]), seeds

    def l3(self, errors: np.ndarray, seeds: np.ndarray, params: tuple) -> np.ndarray:
        threshold = DynamicThreshold(**l3_config(params), seed_errors=seeds)
        out = np.zeros(self.n)
        out[128:] = [threshold.update(float(e)) for e in errors]
        return out


def _singles(chan_id: str) -> dict:
    """Every guard alone, static, L2 alone and the three forecasters alone."""
    chan = _Channel(chan_id)
    out = {}
    for name, margin in product(GUARDS, MARGINS):
        score = chan.guard(name, margin)
        out["guard", name, margin] = chan.score(score >= 1, score)
    for margin in MARGINS:
        score = chan.static(margin)
        out["static", margin] = chan.score(score >= 1, score)
    for params, score in chan.l2(l2_grid()).items():
        for k in DEBOUNCE:
            out["l2", params, k] = chan.score(debounce(score >= 1, k), score)
    for predictor in PREDICTORS:
        errors, seeds = chan.residuals(predictor)
        for params in l3_grid():
            score = chan.l3(errors, seeds, params)
            for k in DEBOUNCE:
                out[predictor, params, k] = chan.score(debounce(score >= 1, k), score)
    return out


def _combined(job: tuple) -> dict:
    """L1 alone and the hybrids, with the margins and shortlists already chosen."""
    chan_id, margins, top2, top3 = job
    chan = _Channel(chan_id)
    silent = np.zeros(chan.n)
    l1 = np.maximum.reduce([silent] + [chan.guard(n, m) for n, m in margins.items()])
    out = {("l1", None, k): chan.score(debounce(l1 >= 1, k), l1) for k in DEBOUNCE}
    l2 = chan.l2(top2) if top2 else {}
    for predictor, shortlist in top3.items():
        errors, seeds = chan.residuals(predictor)
        l3 = {p: chan.l3(errors, seeds, p) for p in shortlist}
        for p2, p3 in product(top2 or [None], shortlist or [None]):
            fused = np.maximum.reduce([l1, l2.get(p2, silent), l3.get(p3, silent)])
            for k in DEBOUNCE:
                out["hybrid_" + predictor, (p2, p3), k] = chan.score(debounce(fused >= 1, k), fused)
    return out


def _verify_job(job: tuple) -> dict:
    """Every chosen configuration through the real Engine."""
    chan_id, configs = job
    chan = _Channel(chan_id)
    data = chan.data
    out = {}
    for name, config in configs.items():
        predictor = VARIANTS[name][1]
        preds = None
        profile = build_profile(chan_id, model_path(data.spacecraft, predictor))
        if "l3" in config.layers:
            preds = predictions(predictor, data.spacecraft, chan.scaled, data.test_cmd)
        out[name] = chan.score(*run_variant(config, profile, data.test, data.test_cmd, preds))
    return out


# ---- the search -----------------------------------------------------------------------------


def _pooled(per_channel: list[dict]) -> dict:
    return {key: aggregate([c[key] for c in per_channel]) for key in per_channel[0]}


def _candidate(metrics: dict, params: object) -> Candidate:
    delay = metrics["delay_median"]
    return Candidate(
        recall=metrics["event_recall"],
        fa=metrics["fa_per_1000"],
        duty=metrics["duty"],
        delay=float("inf") if delay is None else delay,
        params=params,
    )


def _family(pooled: dict, name: str) -> list[Candidate]:
    """params are (setting, debounce); listed with the higher debounce first."""
    return [
        _candidate(metrics, (key[1], key[2]))
        for key, metrics in pooled.items()
        if key[0] == name
    ]


def _config(name: str, best: Candidate | None, margins: dict) -> EngineConfig:
    """The EngineConfig of a winner; a variant with none is disabled and never alarms."""
    layers = VARIANTS[name][0]
    if best is None:
        return EngineConfig({}, {}, {}, 1, layers if name == "static" else ())
    if name == "static":
        return EngineConfig({"static": best.params}, {}, {}, 1, layers)
    setting, k = best.params
    l2 = l3 = {}
    if name == "l2":
        l2 = l2_config(setting)
    elif name in ("last_value", "l3_fp32", "l3_int8"):
        l3 = l3_config(setting)
    elif name.startswith("hybrid"):
        p2, p3 = setting
        l2 = {} if p2 is None else l2_config(p2)
        l3 = {} if p3 is None else l3_config(p3)
        layers = ("l1",) + (("l2",) if l2 else ()) + (("l3",) if l3 else ())
    return EngineConfig(dict(margins) if "l1" in layers else {}, l2, l3, k, layers)


def _write(path, doc: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


def tune() -> None:
    started = time.perf_counter()
    dev = load_split().dev
    with ProcessPoolExecutor(WORKERS) as pool:
        singles = _pooled(list(pool.map(_singles, dev)))
        print(f"single layers scored ({time.perf_counter() - started:.0f} s)", flush=True)

        costs = {
            g: {m: singles["guard", g, m]["fa_per_1000"] for m in MARGINS} for g in GUARDS
        }
        margins = guard_margins(costs)
        families = {
            "static": [_candidate(singles["static", m], m) for m in reversed(MARGINS)],
            "l2": _family(singles, "l2"),
            "last_value": _family(singles, "last_value"),
            "l3_fp32": _family(singles, "fp32"),
            "l3_int8": _family(singles, "int8"),
        }
        top2 = top_params(families["l2"], TOP)
        top3 = {p: top_params(families["l3_" + p], TOP) for p in ("fp32", "int8")}
        jobs = [(c, margins, top2, top3) for c in dev]
        combined = _pooled(list(pool.map(_combined, jobs)))
        print(f"combinations scored ({time.perf_counter() - started:.0f} s)", flush=True)

        for name in ("l1", "hybrid_fp32", "hybrid_int8"):
            families[name] = _family(combined, name)
        winners = {name: select(families[name]) for name in VARIANTS}
        configs = {
            name: _config(name, winners[name], margins) for name in VARIANTS
        }
        checked = list(pool.map(_verify_job, [(c, configs) for c in dev]))

    report = {}
    for name in VARIANTS:
        metrics = aggregate([c[name] for c in checked])
        best = winners[name]
        if best is not None:  # the search and the Engine must tell the same story
            got = _candidate(metrics, best.params)
            if not np.allclose((got.recall, got.fa, got.duty), (best.recall, best.fa, best.duty)):
                raise RuntimeError(f"{name}: the Engine gives {got}, the search gave {best}")
        report[name] = {
            "feasible": best is not None,
            "candidates": len(families[name]),
            "within_budget": sum(map(feasible, families[name])),
            "config": json.loads(configs[name].to_json()),
            "dev": metrics,
        }

    tuned = {name: json.loads(config.to_json()) for name, config in configs.items()}
    _write(TUNED_PATH, tuned | {"served_model": None})
    scalers = load_scalers()
    profiles = {}
    for chan_id in labeled_channels():
        data = load_channel(chan_id, Access.TRAIN)
        profiles[chan_id] = asdict(fit_guards(data.train, data.train_cmd, scalers[chan_id]))
    _write(GUARDS_PATH, {"margins": margins, "channels": profiles})
    _write(
        TUNING_PATH,
        {
            "note": "Dev channels only. Event metrics pooled over channels.",
            "dev_channels": dev,
            "budget": {"fa_per_1000": FA_BUDGET, "duty": DUTY_CAP, "guard_fa": GUARD_BUDGET},
            "guard_margin_fa_per_1000": costs,
            "guard_margins": margins,
            "disabled_guards": [g for g in GUARDS if g not in margins],
            "shortlist": {"l2": top2, "l3": top3},
            "variants": report,
            "served": None,
            "environment": {"python": platform.python_version(), "numpy": np.__version__},
            "wall_seconds": round(time.perf_counter() - started, 1),
        },
    )


def serve() -> None:
    """Pick the served model from dev recall and the measured engine p95."""
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["engine"]
    recall, p95 = {}, {}
    for precision in ("fp32", "int8"):
        row = tuning["variants"]["hybrid_" + precision]
        if not row["feasible"]:
            continue
        recall[precision] = row["dev"]["event_recall"]
        # one intra-op thread is what the engine runs with; the slower spacecraft decides
        p95[precision] = max(
            craft[precision]["threads"]["1"]["median"]["p95_ms"]
            for craft in bench["models"].values()
        )
    if not recall:
        raise SystemExit("no hybrid variant is within the budget: nothing to serve")
    served = choose_served(recall, p95)
    doc = json.loads(TUNED_PATH.read_text(encoding="utf-8"))
    _write(TUNED_PATH, doc | {"served_model": served})
    tuning["served"] = {"model": served, "dev_recall": recall, "engine_p95_ms": p95}
    _write(TUNING_PATH, tuning)
    print(f"served_model = {served}: dev recall {recall}, engine p95 ms {p95}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--serve", action="store_true")
    if parser.parse_args().serve:
        serve()
        return
    tune()
    for name, row in json.loads(TUNING_PATH.read_text("utf-8"))["variants"].items():
        dev = row["dev"]
        print(
            f"{name:12} feasible={row['feasible']} recall={dev['event_recall']:.3f} "
            f"fa={dev['fa_per_1000']:.3f} duty={dev['duty']:.4f}"
        )


if __name__ == "__main__":
    main()
