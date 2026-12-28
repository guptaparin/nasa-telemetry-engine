import numpy as np

from telemetry_engine.data.scaling import Scaler
from telemetry_engine.eval.smoke import eligibility, throughput
from telemetry_engine.layers.guards import GuardProfile


def profile(command=False, replay=False, natural=0):
    return GuardProfile(
        lo=0,
        hi=1,
        max_step=1,
        max_flat_run=1,
        responsive_cmds={0: 1.0, 3: 0.9} if command else {},
        natural_replay_run=natural,
        eligible={
            "bounds": True,
            "flatline": True,
            "slew": True,
            "command": command,
            "replay": replay,
        },
    )


def channel(flat=False, activated=False):
    values = np.zeros(400) if flat else np.sin(np.arange(400))
    cmd = np.zeros((400, 1))
    if activated:
        cmd[10:300:20, 0] = 1
    return values, cmd, Scaler(0, 1)


def test_eligibility_counts_and_explains_abstentions():
    profiles = {"A": profile(command=True, replay=True), "B": profile(), "C": profile()}
    data = {"A": channel(activated=True), "B": channel(flat=True), "C": channel(activated=True)}
    report = eligibility(profiles, data)
    assert report["channels"] == 3
    assert report["eligible"] == {
        "bounds": 3, "flatline": 3, "slew": 3, "command": 1, "replay": 1,
    }
    assert report["command"] == {
        "channels_with_a_command_activated_5_times": 2,
        "eligible_channels": ["A"],
        "responsive_commands_total": 2,
    }
    assert report["replay"] == {
        "abstains_flat_train": ["B"],
        "abstains_natural_run_half_of_train": ["C"],
    }


def test_throughput_counts_every_frame():
    seen = []

    class Recorder:
        def step(self, frame):
            seen.append(frame.seq)

    result = throughput(lambda chan: Recorder(), {"A": (np.zeros(5), np.zeros((5, 2)))})
    assert seen == [0, 1, 2, 3, 4]
    assert result["frames"] == 5 and result["frames_per_second"] > 0
