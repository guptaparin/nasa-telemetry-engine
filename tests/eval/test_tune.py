"""The tuning rules (design §4.5, §5.1, §5.6, §7). No tuning run happens here."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from telemetry_engine.config import EngineConfig
from telemetry_engine.data.channels import Access, labeled_channels, load_channel
from telemetry_engine.data.scaling import fit_scaler, load_scalers
from telemetry_engine.engine import ChannelProfile, Engine
from telemetry_engine.eval.evaluate import (
    ARTIFACTS,
    VARIANTS,
    debounce,
    load_tuned,
    run_variant,
)
from telemetry_engine.eval.tune import (
    Candidate,
    choose_served,
    guard_margins,
    l2_grid,
    l3_grid,
    select,
    top_params,
)
from telemetry_engine.layers.guards import fit_guards
from telemetry_engine.types import Frame


def C(recall, fa, duty, **more):
    return Candidate(recall, fa, duty, **more)


def test_budget_beats_recall():
    over, within = C(recall=0.9, fa=1.4, duty=0.01), C(recall=0.6, fa=0.9, duty=0.01)
    assert select([over, within]).recall == 0.6


def test_duty_cap():
    assert select([C(recall=1, fa=0.1, duty=0.4)]) is None


def test_ties_prefer_fewer_false_alarms():
    assert select([C(0.6, 0.9, 0.01), C(0.6, 0.3, 0.01)]).fa == 0.3


def test_then_lower_delay_then_the_first_listed():
    a, b, c = C(0.6, 0.3, 0.01, delay=9, params="a"), C(0.6, 0.3, 0.01, delay=4, params="b"), None
    c = C(0.6, 0.3, 0.01, delay=4, params="c")
    assert select([a, b, c]).params == "b"


def test_the_budget_itself_is_allowed():
    assert select([C(0.5, 1.0, 0.07)]) is not None
    assert select([C(0.5, 1.0, 0.0701)]) is None


def test_each_guard_gets_the_smallest_margin_within_budget():
    costs = {
        "bounds": {1.0: 0.5, 1.25: 0.1, 1.5: 0.0},
        "replay": {1.0: 0.4, 1.25: 0.3, 1.5: 0.2},  # never affordable: disabled
    }
    assert guard_margins(costs) == {"bounds": 1.25}


def test_grids_match_the_design_and_start_with_the_highest_limits():
    assert len(l2_grid()) == 2 * 12 * 12 and len(set(l2_grid())) == 288
    assert {level for _, level, _ in l2_grid()} == {3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128}
    assert len(l3_grid()) == 2 * 3 * 6 * 4 and len(set(l3_grid())) == 144
    assert l2_grid()[0][1:] == (128, 128) and l3_grid()[0][2:] == (12, 4)


def test_top_params_ranks_distinct_settings_by_their_best_debounce():
    cands = [
        C(0.5, 0.1, 0.01, params=("p", 5)),
        C(0.9, 0.5, 0.01, params=("p", 1)),
        C(0.7, 0.1, 0.01, params=("q", 3)),
        C(1.0, 3.0, 0.01, params=("r", 1)),  # over budget
    ]
    assert top_params(cands, 10) == ["p", "q"]
    assert top_params(cands, 1) == ["p"]


def test_served_model_is_the_faster_one_unless_it_loses_recall():
    assert choose_served({"fp32": 0.8, "int8": 0.8}, {"fp32": 1.0, "int8": 0.7}) == "int8"
    assert choose_served({"fp32": 0.8, "int8": 0.7}, {"fp32": 1.0, "int8": 0.7}) == "fp32"
    assert choose_served({"fp32": 0.7, "int8": 0.8}, {"fp32": 0.5, "int8": 0.7}) == "int8"


def test_eight_variants():
    assert list(VARIANTS) == [
        "static", "l1", "l2", "last_value", "l3_fp32", "l3_int8", "hybrid_fp32", "hybrid_int8",
    ]


def test_debounce_matches_the_engine():
    rng = np.random.default_rng(20261228)
    train = rng.normal(0, 0.1, 2000)
    test = rng.normal(0, 0.1, 600) + np.repeat(rng.integers(0, 2, 60), 10) * 1.0
    scaler = fit_scaler(train)
    cmds = np.zeros((len(train), 2))
    profile = ChannelProfile(
        "X-1", "SMAP", scaler, fit_guards(train, cmds, scaler), np.zeros(0)
    )
    for k in (1, 3, 5):
        config = EngineConfig({}, {"ewma": 0.1, "level_limit": 3, "roll_limit": 3}, {}, k, ("l2",))
        engine = Engine(profile, config, None)
        verdicts = [engine.step(Frame(i, float(x), np.zeros(2))) for i, x in enumerate(test)]
        fused = np.array([v.fused for v in verdicts])
        assert debounce(fused >= 1, k).tolist() == [v.alarm for v in verdicts]
        assert 0 < sum(v.alarm for v in verdicts) < len(verdicts)


@pytest.mark.parametrize(
    ("variant", "layers"), [("static", ("static",)), ("l2", ()), ("hybrid_fp32", ())]
)
def test_a_disabled_variant_never_alarms(variant, layers):
    train = np.random.default_rng(1).normal(0, 0.1, 500)
    scaler = fit_scaler(train)
    profile = ChannelProfile(
        "X-1", "SMAP", scaler, fit_guards(train, np.zeros((500, 1)), scaler), np.zeros(0)
    )
    config = EngineConfig({}, {}, {}, 1, layers)
    alarm, fused = run_variant(config, profile, np.full(50, 9.0), np.zeros((50, 1)), None)
    assert variant in VARIANTS and not alarm.any() and not fused.any()


def test_committed_artifacts_match_the_train_data_and_load():
    """A check on the committed files: guard profiles and the tuned configuration."""
    saved = json.loads((ARTIFACTS / "guards.json").read_text("utf-8"))
    scalers = load_scalers()
    assert sorted(saved["channels"]) == labeled_channels()
    for chan_id in labeled_channels()[:8]:
        data = load_channel(chan_id, Access.TRAIN)
        fresh = asdict(fit_guards(data.train, data.train_cmd, scalers[chan_id]))
        assert saved["channels"][chan_id] == json.loads(json.dumps(fresh))
    configs, served = load_tuned()
    assert served in ("fp32", "int8") and list(configs) == list(VARIANTS)
    assert configs["hybrid_fp32"].margins == saved["margins"]
    assert configs["l1"].margins == saved["margins"]
