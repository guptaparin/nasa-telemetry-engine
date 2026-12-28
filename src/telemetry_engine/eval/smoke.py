"""Milestone 2 check: do L1, L2 and the static baseline run, and how fast?

Reports guard eligibility and throughput only. No accuracy is measured: the settings are
untuned and no label is read. Run it alone, because it times code.
"""

import json
import platform
import time
from collections.abc import Callable

import numpy as np

from telemetry_engine.baseline import StaticBaseline
from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, labeled_channels, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import is_flat, load_scalers
from telemetry_engine.data.split import load_split
from telemetry_engine.engine import ChannelProfile, Engine
from telemetry_engine.layers.guards import MIN_ACTIVATIONS, activations, fit_guards
from telemetry_engine.types import Frame

RESULT_PATH = REPO_ROOT / "results" / "stream_smoke.json"
UNTUNED = EngineConfig(
    margins={"bounds": 1.5, "flatline": 1.5, "slew": 1.5, "command": 1.0, "replay": 1.25},
    l2={"ewma": 0.02, "level_limit": 6.0, "roll_limit": 8.0},
    l3={},
    debounce=3,
    layers=("l1", "l2"),
)


def eligibility(profiles: dict, data: dict) -> dict:
    """profiles: channel -> GuardProfile. data: channel -> (train, train_cmd, scaler)."""
    names = ("bounds", "flatline", "slew", "command", "replay")
    activated = [
        chan
        for chan, (_, cmd, _) in data.items()
        if any(len(activations(cmd[:, k])) >= MIN_ACTIVATIONS for k in range(cmd.shape[1]))
    ]
    no_replay = [c for c in profiles if not profiles[c].eligible["replay"]]
    return {
        "channels": len(profiles),
        "eligible": {n: sum(p.eligible[n] for p in profiles.values()) for n in names},
        "command": {
            "channels_with_a_command_activated_5_times": len(activated),
            "eligible_channels": [c for c in profiles if profiles[c].eligible["command"]],
            "responsive_commands_total": sum(len(p.responsive_cmds) for p in profiles.values()),
        },
        "replay": {
            "abstains_flat_train": [c for c in no_replay if is_flat(data[c][0])],
            "abstains_natural_run_half_of_train": [
                c for c in no_replay if not is_flat(data[c][0])
            ],
        },
    }


def throughput(make: Callable, streams: dict) -> dict:
    """Time .step() over every frame. make(chan) builds a fresh detector outside the timer."""
    frames = 0
    elapsed = 0.0
    for chan, (values, cmds) in streams.items():
        detector = make(chan)
        batch = [Frame(i, float(v), c) for i, (v, c) in enumerate(zip(values, cmds, strict=True))]
        start = time.perf_counter()
        for frame in batch:
            detector.step(frame)
        elapsed += time.perf_counter() - start
        frames += len(batch)
    return {
        "frames": frames,
        "seconds": round(elapsed, 3),
        "frames_per_second": round(frames / elapsed) if elapsed else 0,
    }


def build_report() -> dict:
    scalers = load_scalers()
    dev = load_split().dev
    train = {c: load_channel(c, Access.TRAIN) for c in labeled_channels()}
    data = {c: (d.train, d.train_cmd, scalers[c]) for c, d in train.items()}
    guards = {c: fit_guards(*data[c]) for c in data}
    profiles = {
        c: ChannelProfile(c, train[c].spacecraft, scalers[c], guards[c], np.zeros(0)) for c in dev
    }
    loaded = {c: load_channel(c, Access.DEV) for c in dev}
    streams = {c: (d.test, d.test_cmd) for c, d in loaded.items()}

    def engine(*layers):
        config = EngineConfig(**UNTUNED.__dict__ | {"layers": layers})
        return lambda c: Engine(profiles[c], config, None)

    return {
        "note": "Untuned settings. Eligibility and speed only; no accuracy is measured.",
        "environment": {
            "cpu": platform.processor(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "settings": json.loads(UNTUNED.to_json()),
        "dev_channels": dev,
        "eligibility_dev": eligibility({c: guards[c] for c in dev}, {c: data[c] for c in dev}),
        "eligibility_all_81_train_only": eligibility(guards, data),
        "throughput_dev_test_streams": {
            "l1": throughput(engine("l1"), streams),
            "l2": throughput(engine("l2"), streams),
            "l1_l2": throughput(engine("l1", "l2"), streams),
            "static": throughput(lambda c: StaticBaseline(profiles[c], margin=1.5), streams),
        },
    }


def main() -> None:
    report = build_report()
    RESULT_PATH.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
