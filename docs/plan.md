# NASA Telemetry Anomaly Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a causal, fixed-memory anomaly and spoofing detector for real SMAP/MSL telemetry, with honest benchmarks and a local mission-control console.

**Architecture:** One Python `Engine` class combines train-calibrated guards, a statistical layer and an ONNX TCN with a dynamic threshold. Tuning, the test evaluation, the fault campaign and the live API all use that same class. A Next.js console reads live SSE frames and saved result JSON.

**Tech Stack:** Python 3.12, NumPy, PyArrow, ONNX Runtime, FastAPI, PyTorch (training only), pytest, ruff; Next.js 16, React 19, TypeScript, Vitest.

**Spec:** `docs/design.md`. Section numbers below (§) refer to it.

## Global Constraints

- CPU only. p95 below 5 ms per frame for the full engine.
- Runtime code must not import `torch`.
- Every displayed metric comes from a file in `results/`. No placeholders and no synthetic fallback data.
- Only `eval/run_test.py`, `faults/campaign.py` and `api/` may use `Access.FINAL_EVAL`.
- `data/split.json` and past lines of `results/test_runs.jsonl` never change.
- Raw data stays gitignored in `data/raw/`.
- Say "81 labeled channels (82 label rows)".
- Seed 20261228 everywhere randomness is used.
- Per-channel jobs use at most 6 processes. Latency benchmarks run alone.
- Pin exact versions in `requirements.lock.txt` and `web/package-lock.json`. Use the TypeScript version `create-next-app` selects.

## Review Focus

1. **Interrupted or corrupted download:** the next run repairs it, and a partial file is never read. (Task 1.2)
2. **NaN values and sequence gaps:** they raise an alarm and never poison later scores. (Task 2.5)
3. **Flat train channels:** no division by zero and no permanent alarm caused by zero variance. (Tasks 1.4, 4.2)
4. **Browser closed or reloaded mid-stream:** the session is cleaned up, and four reloads do not lock the user out. (Task 5.3)
5. **Port already in use, or a project path with spaces:** the launcher explains the problem or works. (Task 7.1)

## Checkpoint procedure (every milestone)

- [ ] Run the milestone's verification commands and read the full output.
- [ ] Run `ruff check .`, `pytest -n 4` and, from Milestone 6, `npm --prefix web test`, all at the same time.
- [ ] Commit the work.
- [ ] Update the status table and "Learned so far" in `CLAUDE.md`, then commit.
- [ ] Report results, including bad ones, and **STOP** until the user approves the next milestone.

## File Map

```
src/telemetry_engine/
  types.py                 Frame, Verdict, Interval
  data/    download.py manifest.py channels.py scaling.py split.py audit.py
  stream/  ring.py
  layers/  guards.py replay.py statistical.py threshold.py predictor.py
  engine.py  baseline.py  config.py
  train/   windows.py model.py fit.py export.py
  eval/    metrics.py tune.py run_test.py ledger.py
  faults/  inject.py campaign.py
  bench/   latency.py
  api/     app.py sessions.py schemas.py
tests/                     mirrors the package
data/manifest.json  data/split.json
artifacts/                 *.onnx, scalers.json, guards.json, tuned_config.json
results/                   *.json, test_runs.jsonl
web/                       Next.js console
start.ps1  start.sh  LICENSE  README.md
```

Test steps below give the assertions. Write them first, run them to see them fail, implement, run them again, then commit with the message shown.

---

## Milestone 1: Data foundation

### Task 1.1: Project scaffold

**Files:** Create `pyproject.toml`, `.gitignore`, `src/telemetry_engine/__init__.py`, `src/telemetry_engine/types.py`, `tests/test_types.py`

**Interfaces – Produces:**
- `Interval(start: int, end: int)`: frozen, inclusive; `.length`; `.overlaps(other) -> bool`
- `Frame(seq: int, value: float, cmd: np.ndarray)`
- `Verdict(seq: int, fused: float, alarm: bool, scores: dict[str, float], reasons: list[str], pred: float | None, band: tuple[float, float] | None)`

- [ ] Run `git init -b main`. Ignore `.venv/`, `data/raw/`, `node_modules/`, `.next/`, `__pycache__/`.
- [ ] Create the venv. Extras: runtime (`numpy pyarrow onnxruntime fastapi uvicorn sse-starlette pydantic psutil`), `train` (`torch onnx onnxscript`), `dev` (`pytest pytest-xdist httpx ruff`). Freeze to `requirements.lock.txt`.
- [ ] Test:
```python
def test_interval_is_inclusive():
    assert Interval(5, 7).length == 3
    assert Interval(5, 7).overlaps(Interval(7, 9))
    assert not Interval(5, 7).overlaps(Interval(8, 9))
```
- [ ] Implement, pass, commit `chore: scaffold project`. The first commit also contains the three docs.

### Task 1.2: Verified download

**Files:** Create `data/download.py`, `data/manifest.py`, `data/manifest.json`; Test `tests/data/test_download.py`

**Interfaces – Produces:**
- `Manifest.load(path) -> Manifest`; entries `{path, size, file_sha256, array_sha256}`
- `array_sha256(a: np.ndarray) -> str` over C-order `<f8` bytes, columns `value, cmd_0..cmd_N` in numeric order
- `ensure_data(root: Path, source: Literal["hf", "tranad"] = "hf") -> None`; raises `ChecksumError`
- CLI: `python -m telemetry_engine.data.download [--source tranad] [--write-manifest]`

- [ ] Tests, using a local HTTP server fixture and no internet:
```python
def test_corrupt_file_is_redownloaded(server, root):
    ensure_data(root); target(root).write_bytes(b"partial")
    ensure_data(root)
    assert sha256(target(root)) == expected
def test_wrong_remote_bytes_raise_and_leave_no_file(bad_server, root):
    with pytest.raises(ChecksumError): ensure_data(root)
    assert not target(root).exists()
def test_command_columns_sort_numerically():
    assert ordered_columns(["cmd_10", "cmd_2", "value"]) == ["value", "cmd_2", "cmd_10"]
```
- [ ] Implement. Download 8 files at a time to `*.part`, verify, then `os.replace`. Take the pinned revisions and label hash from §2.1.
- [ ] Run `--write-manifest` once. It must check each file against the SHA-256 Hugging Face publishes, and refuse to overwrite an existing manifest.
- [ ] Run `--source tranad` into a temporary folder and compare every `array_sha256`. **If any differ, stop and report.**
- [ ] Commit `feat: verified dataset download`.

### Task 1.3: Loader and access control

**Files:** Create `data/channels.py`; Test `tests/data/test_channels.py`

**Interfaces – Produces:**
- `Access` enum: `TRAIN`, `DEV`, `FINAL_EVAL`
- `ChannelData(chan_id, spacecraft, train, train_cmd, test, test_cmd, events: list[Interval], classes: list[str])`; test fields are `None` under `TRAIN`
- `load_channel(chan_id: str, access: Access) -> ChannelData`; raises `AccessError`
- `labeled_channels() -> list[str]`

- [ ] Tests:
```python
def test_dataset_facts():
    chans = labeled_channels()
    assert len(chans) == 81 and "T-10" not in chans
    d = [load_channel(c, Access.FINAL_EVAL) for c in chans]
    assert sum(len(x.events) for x in d) == 104
    assert sum(len(x.train) for x in d) == 196_321
    assert sum(len(x.test) for x in d) == 509_555
    assert min(e.start for x in d for e in x.events) >= 128
def test_p2_ranges_are_merged():
    assert load_channel("P-2", Access.FINAL_EVAL).events == [Interval(5300, 6575)]
def test_dev_access_rejects_test_channel(a_test_channel):
    with pytest.raises(AccessError): load_channel(a_test_channel, Access.DEV)
def test_final_eval_is_used_only_where_allowed():
    assert modules_mentioning("FINAL_EVAL") <= {"data/channels.py", "eval/run_test.py",
        "faults/campaign.py", "api/app.py", "api/sessions.py"}
```
- [ ] Implement, pass, commit `feat: channel loader with access control`. The two split-dependent tests pass after Task 1.4; commit both tasks together if that is simpler.

### Task 1.4: Scaling, frozen split and audit

**Files:** Create `data/scaling.py`, `data/split.py`, `data/audit.py`, `data/split.json`, `artifacts/scalers.json`, `results/data_audit.json`; Test `tests/data/test_scaling.py`, `tests/data/test_split.py`

**Interfaces – Produces:**
- `Scaler(center: float, scale: float)`; `.transform(x)`; `fit_scaler(train: np.ndarray) -> Scaler` (§5, floor 0.05)
- `is_flat(train) -> bool`: `np.std(train) < 0.01`
- `load_split() -> Split(dev: list[str], test: list[str])`

- [ ] Tests:
```python
def test_flat_channel_uses_floor():
    s = fit_scaler(np.ones(300))
    assert s.scale == 0.05 and np.isfinite(s.transform(np.array([1.0, 2.0]))).all()
def test_split_counts():
    s = load_split()
    assert (len(s.dev), len(s.test)) == (24, 57) and not set(s.dev) & set(s.test)
    assert stratum_counts(s.dev) == {("SMAP", False): 11, ("SMAP", True): 5, ("MSL", False): 6, ("MSL", True): 2}
def test_split_matches_rule():
    assert build_split() == load_split()
```
- [ ] Implement §4.1. The writer refuses to overwrite `split.json`.
- [ ] Write the audit JSON with every fact from the §2 table, and correct `design.md` if any differ.
- [ ] Commit `feat: scaling, frozen split, data audit`.

**Checkpoint 1.** Verify `python -m telemetry_engine.data.download` twice (the second run downloads nothing) and `pytest -n 4`. Report the audit and the split. Follow the checkpoint procedure and **STOP**.

---

## Milestone 2: Streaming core, L1 and L2

### Task 2.1: Ring buffer

**Files:** Create `stream/ring.py`; Test `tests/stream/test_ring.py`

**Interfaces – Produces:** `Ring(capacity: int, width: int = 1, dtype=np.float32)`; `.push(row)`; `.last(n) -> np.ndarray` oldest first; `len()`; `.nbytes`; `.clear()`

- [ ] Tests:
```python
def test_wraps_in_order():
    r = Ring(4)
    for i in range(10): r.push(i)
    assert r.last(4).ravel().tolist() == [6, 7, 8, 9]
def test_memory_never_grows():
    r = Ring(2048); before = r.nbytes
    for i in range(10_000): r.push(i)
    assert r.nbytes == before and len(r) == 2048
```
- [ ] Implement with a doubled array so `last` returns a contiguous view. Commit `feat: fixed-memory ring buffer`.

### Task 2.2: Bounds, flatline, slew and command-response guards

**Files:** Create `layers/guards.py`; Test `tests/layers/test_guards.py`

**Interfaces**
- Consumes: `Scaler`, `is_flat`
- Produces: `GuardProfile` with `lo, hi, max_step, max_flat_run, responsive_cmds: dict[int, float], natural_replay_run, eligible: dict[str, bool]`; `fit_guards(train, train_cmd, scaler) -> GuardProfile`; `Guards(profile, scaler, margins: dict[str, float])`; `.update(frame: Frame) -> dict[str, float]` with keys `bounds, flatline, slew, command`

- [ ] Tests, where `run(g, xs)` returns the per-guard maximum:
```python
def test_nominal_train_replay_is_silent(train):  # margin 1.25
    assert max(run(guards(train, 1.25), train).values()) < 1
def test_each_fault_trips_its_guard(sine):
    assert run(guards(sine), with_spike(sine))["slew"] >= 1
    assert run(guards(sine), with_offset(sine, 5))["bounds"] >= 1
    assert run(guards(sine), with_hold(sine, 200))["flatline"] >= 1
def test_flat_channel_disables_flatline():
    p = fit_guards(np.ones(400), no_cmds(400), Scaler(1, .05))
    assert not p.eligible["flatline"]
def test_two_missing_responses_alarm_but_one_does_not(cmd_series):
    assert run(guards(cmd_series), drop_responses(cmd_series, 1))["command"] < 1
    assert run(guards(cmd_series), drop_responses(cmd_series, 2))["command"] >= 1
```
- [ ] Implement §5.1. An activation is a 0→1 edge. A response is `max|x[t+k] − x[t]| > 0.5 × scale` for k in 1..10. Score = observed ÷ limit; ineligible guards return 0.
- [ ] Commit `feat: deterministic guards`.

### Task 2.3: Replay guard

**Files:** Create `layers/replay.py`; Test `tests/layers/test_replay.py`

**Interfaces – Produces:** `ReplayGuard(natural_run: int, scale: float, margin: float, eligible: bool)`; `.update(x: float) -> float`; `.lag -> int | None`; `longest_natural_run(train, scale) -> int`

- [ ] Tests:
```python
def test_exact_replay_is_found_with_its_lag(noise_walk):
    g, s = feed(noise_walk_with_replay(start=1000, lag=600, n=200))
    assert s[1000:1200].max() >= 1 and g.lag == 600
def test_noise_above_tolerance_evades():  # documented blind spot
    assert feed(noisy_replay(sigma=1.0))[1].max() < 1
def test_constant_signal_never_alarms():
    assert feed(np.ones(3000))[1].max() == 0
def test_periodic_train_abstains(sine):
    assert not fit_guards(sine, no_cmds(len(sine)), fit_scaler(sine)).eligible["replay"]
```
- [ ] Implement §5.2 with one vectorized run-length update per frame:
```python
match = np.abs(x - lagged) <= 0.1 * scale     # lagged[i] is the value (64 + i) frames ago
run = np.where(match, run + 1, 0)
changes = np.where(match, changes + stepped, 0)   # stepped: |x_t − x_{t−1}| > 0.1 * scale
```
  Not eligible when the natural run reaches half the train length.
- [ ] Commit `feat: near-duplicate replay guard`.

### Task 2.4: L2 statistical layer

**Files:** Create `layers/statistical.py`; Test `tests/layers/test_statistical.py`

**Interfaces – Produces:** `Statistical(scaler, ewma: float, level_limit: float, roll_limit: float)`; `.update(x) -> float`

- [ ] Tests:
```python
def test_slow_drift_is_caught(quiet): assert scores(quiet + ramp(10))[-1] >= 1
def test_quiet_signal_stays_low(quiet): assert scores(quiet).max() < 1
def test_constant_window_has_finite_score(): assert np.isfinite(scores(np.ones(500))).all()
```
- [ ] Implement §5.3, commit `feat: statistical layer`.

### Task 2.5: Engine shell and static baseline

**Files:** Create `config.py`, `engine.py`, `baseline.py`; Test `tests/test_engine.py`

**Interfaces**
- Consumes: Tasks 2.1–2.4
- Produces: `EngineConfig` (frozen dataclass; `.sha256()`; JSON round trip) with fields `margins, l2, l3, debounce, layers`; `Predictor` protocol `.predict(values, cmds) -> float`; `Engine(chan: ChannelProfile, config, predictor: Predictor | None)`; `.step(frame) -> Verdict`; `.state_bytes -> int`; `ChannelProfile(chan_id, spacecraft, scaler, guards, seed_errors)`; `StaticBaseline(profile, margin)` with the same `.step`

- [ ] Tests:
```python
def test_nan_alarms_then_recovers(engine, quiet):
    v = [engine.step(f) for f in frames(quiet, nan_at=300)]
    assert v[300].alarm and "invalid_value" in v[300].reasons
    assert not any(x.alarm for x in v[301:])
def test_sequence_gap_restarts_warmup(engine):
    assert "sequence_gap" in step_after_gap(engine, 500).reasons
def test_engine_is_causal(make_engine, xs):
    a = run(make_engine(), xs); b = run(make_engine(), np.r_[xs[:700], xs[700:] * -1])
    assert a[:700] == b[:700]
def test_state_is_constant_size(engine, xs):
    n = engine.state_bytes; run(engine, xs); assert engine.state_bytes == n
```
- [ ] Implement §5: fuse by maximum, then debounce. `invalid_value` and `sequence_gap` skip the debounce. Commit `feat: engine and static baseline`.

**Checkpoint 2.** Verify the tests, then run L1, L2 and the static baseline on the 24 dev channels. Report guard eligibility counts, *especially command-response*, and frames per second. No accuracy claims yet. **STOP**.

---

## Milestone 3: Forecaster and ONNX

### Task 3.1: Windows and model

**Files:** Create `train/windows.py`, `train/model.py`; Test `tests/train/test_model.py`

**Interfaces – Produces:**
- `make_windows(chan, scaler, part: Literal["fit", "val"]) -> tuple[X, y]`; `X: (n, 1 + C, 128)`, float32. In the column for time *i*, channel 0 is the scaled value at *i* and the rest are the commands at *i + 1*.
- `TCN(n_cmd: int)`; `forward(x: (B, 1 + C, 128)) -> (B, 1)`

- [ ] Tests:
```python
def test_window_alignment():  # value = t, cmd_0 = t
    X, y = make_windows(ramp_channel(), Scaler(0, 1), "fit")
    assert X[0, 0, -1] == y[0] - 1 and X[0, 1, -1] == y[0]
def test_param_count(): assert n_params(TCN(24)) == 31_905 and n_params(TCN(54)) == 32_865
def test_val_targets_come_after_fit_targets(): assert max(fit_target_idx) < min(val_target_idx)
```
  (The alignment test disables the ±10 clip through a parameter.)
- [ ] Implement §5.4, commit `feat: TCN and window builder`.

### Task 3.2: Training

**Files:** Create `train/fit.py`; Test `tests/train/test_fit.py`

**Interfaces – Produces:** `fit(spacecraft: str, max_epochs=40, patience=5) -> TrainReport`; writes `artifacts/{smap,msl}.pt` (gitignored) and `results/training.json` with losses, last-value validation loss, wall time and seed

- [ ] Tests: `test_fit_reduces_loss_on_small_ar_series` (final < 0.5 × first), `test_same_seed_same_loss` (`==` with one thread).
- [ ] Implement: Adam 1e-3, batch 256, Huber δ=1, 512 windows per channel per epoch. Load with `Access.TRAIN`.
- [ ] Time one epoch first. If the projected total for both models exceeds 15 minutes, lower the window cap and record it.
- [ ] Train SMAP then MSL. Commit `feat: train forecasters`.

### Task 3.3: ONNX export and predictors

**Files:** Create `train/export.py`, `layers/predictor.py`; Test `tests/layers/test_predictor.py`

**Interfaces – Produces:** `export_fp32(spacecraft)`, `quantize_int8(spacecraft)` → `artifacts/{smap,msl}_{fp32,int8}.onnx`; `OrtPredictor(path, intra_threads=1)`; `PrecomputedPredictor(preds)`; `LastValuePredictor()`; `predict_series(path, values, cmds) -> np.ndarray` (batched, NaN for the first 128)

- [ ] Tests:
```python
def test_fp32_matches_torch(): assert max_abs_diff(torch_out, ort_out) < 1e-4
def test_batched_equals_streaming(): np.testing.assert_allclose(batched, streamed, atol=1e-5)
def test_runtime_does_not_import_torch():
    code = "import sys, telemetry_engine.engine, telemetry_engine.layers.predictor; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
```
- [ ] Implement with `quantize_static` (QDQ, per-channel) and 512 calibration windows from train. Record the FP32/INT8 output difference without asserting it is small.
- [ ] Commit `feat: ONNX FP32 and INT8 models`.

### Task 3.4: Model benchmark

**Files:** Create `bench/latency.py`; Test `tests/bench/test_latency.py`

**Interfaces – Produces:** `summarize(ns: np.ndarray) -> {"p50_ms", "p95_ms", "p99_ms"}`; CLI `python -m telemetry_engine.bench.latency --scope model|engine` → `results/edge_bench.json`

- [ ] Tests: `summarize` on a known array; the output JSON has CPU, OS, power mode, versions, file KB, memory and five repeats for each thread count.
- [ ] Implement §7, with each configuration in a fresh subprocess. Run it alone. Commit `feat: edge benchmark`.

**Checkpoint 3.** Verify the tests and the regenerated benchmark. Report validation loss vs last-value, training time, FP32 vs INT8 size and latency, and the thread sweep. **STOP**.

---

## Milestone 4: Threshold, tuning and the test evaluation

### Task 4.1: Metrics

**Files:** Create `eval/metrics.py`; Test `tests/eval/test_metrics.py`

**Interfaces – Produces:** `to_events(alarm: np.ndarray, gap=10) -> list[Interval]`; `score_channel(alarm, fused, truth: list[Interval]) -> ChannelScore`; `aggregate(scores) -> dict`; `bootstrap_ci(scores, fn, n=1000, seed=20261228) -> tuple[float, float]`; `range_precision(pred, truth) -> float`, `range_recall(...)`, `range_f1(...)`; `average_precision(score, y) -> float`; `pa_f1_legacy(...)`

- [ ] Tests with hand-computed values:
```python
def test_event_counts():  # truth [10,19],[50,59]; alarms [12,13],[80,80]; n = 100
    s = score_channel(alarm, alarm.astype(float), truth)
    assert (s.tp, s.fn, s.fp) == (1, 1, 1) and s.delays == [2]
    assert s.fa_per_1000 == pytest.approx(1000 / 80) and s.duty == pytest.approx(1 / 80)
def test_always_on_alarm_is_exposed():
    s = score_channel(np.ones(100, bool), np.ones(100), [Interval(10, 19)])
    assert s.duty == 1.0 and range_precision([Interval(0, 99)], [Interval(10, 19)]) == pytest.approx(0.1)
def test_random_scores_match_prevalence(): assert average_precision(rand, y) == pytest.approx(y.mean(), abs=.02)
def test_gap_merging(): assert to_events(mask([0, 11])) == [Interval(0, 11)] and len(to_events(mask([0, 12]))) == 2
```
  (Frames 0 and 11 have a gap of 10.)
- [ ] Implement §4.4, commit `feat: honest metrics`.

### Task 4.2: Dynamic threshold

**Files:** Create `layers/threshold.py`; Test `tests/layers/test_threshold.py`

**Interfaces – Produces:** `DynamicThreshold(alpha, history: int, z_floor, eps_min, seed_errors)`; `.update(scaled_abs_residual) -> float` (score); `.epsilon -> float`

- [ ] Tests:
```python
def test_zero_error_history_does_not_alarm():
    t = DynamicThreshold(.3, 512, 3, .5, np.zeros(200))
    assert max(t.update(0.01) for _ in range(500)) < 1
def test_burst_alarms_quickly(): assert first_alarm(low_errors, burst_at=600) - 600 <= 10
def test_long_anomaly_does_not_raise_its_own_limit():
    assert eps_after_long_anomaly <= 1.5 * eps_before
def test_current_frame_is_excluded(): assert eps_before_spike == eps_used_on_spike
```
- [ ] Implement §5.5, commit `feat: causal dynamic threshold`.

### Task 4.3: L3 in the engine

**Files:** Modify `engine.py`; Test `tests/test_engine_l3.py`

**Interfaces – Produces:** `build_profile(chan_id: str, model_path: Path) -> ChannelProfile`, which fills `seed_errors` from the last 20% of train (`Access.TRAIN` only)

- [ ] Tests:
```python
def test_streaming_matches_precomputed(dev_channel):
    a, b = run(engine(OrtPredictor(p))), run(engine(PrecomputedPredictor(predict_series(...))))
    assert [v.alarm for v in a] == [v.alarm for v in b]
def test_warmup_is_silent(): assert all(v.pred is None for v in verdicts[:128])
```
- [ ] Implement. `band` = `pred ± epsilon × scale`; the alarm uses the smoothed error, so one frame outside the band is not always an alarm. Commit `feat: integrate forecaster`.

### Task 4.4: Dev tuning

**Files:** Create `eval/tune.py`, `artifacts/guards.json`, `artifacts/tuned_config.json`, `results/dev_tuning.json`; Test `tests/eval/test_tune.py`

**Interfaces – Produces:** `select(cands: list[Candidate]) -> Candidate | None`; `VARIANTS`: the eight rows of §4.5; `tuned_config.json` keyed by variant plus `served_model`

- [ ] Tests:
```python
def test_budget_beats_recall():
    assert select([C(recall=.9, fa=1.4, duty=.01), C(recall=.6, fa=.9, duty=.01)]).recall == .6
def test_duty_cap(): assert select([C(recall=1, fa=.1, duty=.4)]) is None
def test_ties_prefer_fewer_false_alarms():
    assert select([C(.6, .9, .01), C(.6, .3, .01)]).fa == .3
```
- [ ] Implement §5.1 margins, then the §5.6 grid. Cache residuals and layer scores per channel, and parallelize by channel.
- [ ] Tune all eight variants, then choose `served_model` by §7.
- [ ] Run `bench.latency --scope engine` alone. p95 must be below 5 ms. Commit `feat: dev-tuned configuration`.

### Task 4.5: Final test evaluation

**Files:** Create `eval/ledger.py`, `eval/run_test.py`, `results/test_eval.json`, `results/test_runs.jsonl`, `results/provenance.json`; Test `tests/eval/test_ledger.py`

**Interfaces – Produces:** `Ledger(path).authorize(kind: Literal["eval", "campaign"], config_sha, reason: str | None)`, with reruns counted per kind; raises `RerunError`, `DirtyTreeError`

- [ ] Tests: a dirty tree is refused; a second run without a reason is refused; a second run with a reason appends a line and leaves line 1 byte-identical.
- [ ] Rehearse the whole script with `--dry-run`, which scores the dev channels, writes to a temporary file and logs nothing. Fix all bugs here.
- [ ] Commit everything, then **run the real evaluation once**. Do not change parameters afterwards, whatever the result.
- [ ] Commit `feat: held-out test evaluation`.

**Checkpoint 4.** Report the full ablation table with intervals and breakdowns, whether the TCN beat last-value, whether the false-alarm budget held on test, and full-engine latency. **STOP**.

---

## Milestone 5: Fault suite and API

### Task 5.1: Injectors

**Files:** Create `faults/inject.py`; Test `tests/faults/test_inject.py`

**Interfaces – Produces:** `Mode` enum `DRIFT, FROZEN, REPLAY, STEALTH_BIAS, NOISE_BURST`; `SEVERITIES: dict[Mode, list[float]]`; `Injector(mode, severity, scale, static_limits: tuple[float, float], rng, duration=200)`; `.apply(x: float, history: Ring) -> float`; `.done -> bool`; `inject_array(xs, onset, ...) -> np.ndarray`; `is_noop(clean, injected, scale) -> bool`

- [ ] Tests:
```python
@pytest.mark.parametrize("mode", list(Mode))
def test_only_the_fault_window_changes(mode):
    y = inject_array(xs, 500, mode)
    assert (y[:500] == xs[:500]).all() and (y[700:] == xs[700:]).all()
def test_stealth_stays_inside_static_limits(): assert lo <= y[500:700].min() and y[500:700].max() <= hi
def test_replay_copies_an_earlier_window(): assert any((y[500:700] == xs[s:s+200]).all() for s in range(301))
def test_freezing_a_constant_is_a_noop(): assert is_noop(ones, inject_array(ones, 500, Mode.FROZEN), .05)
```
- [ ] Implement §6. The live API and the campaign share this class. Commit `feat: fault injectors`.

### Task 5.2: Fault campaign

**Files:** Create `faults/campaign.py`, `results/fault_campaign.json`; Test `tests/faults/test_campaign.py`

**Interfaces – Produces:** `find_site(n_test, events) -> Interval`; `paired_detection(clean_alarm, fault_alarm, onset, duration) -> int | None` (frames to detect)

- [ ] Tests:
```python
def test_alarm_also_present_in_clean_copy_does_not_count():
    assert paired_detection(clean=at(510), fault=at(510), onset=500, duration=200) is None
def test_first_new_alarm_counts(): assert paired_detection(at(510), at(510, 530), 500, 200) == 30
def test_every_test_channel_has_a_site(): assert all(find_site(...).length >= 684 for c in split.test)
```
- [ ] Rehearse on dev channels with `--dry-run`. Commit, then run on the 57 test channels through the ledger.
- [ ] Results per mode and severity, for hybrid and static: detection rate with interval, median and p90 time-to-detect, false alarms per 1,000, no-op count, and replay-guard eligibility. Commit `feat: fault campaign`.

### Task 5.3: Live sessions

**Files:** Create `api/sessions.py`; Test `tests/api/test_sessions.py`

**Interfaces – Produces:** `SessionManager(max_sessions=4, idle_seconds=60)`; `.create(channel, start, speed) -> str`; `.events(id) -> AsyncIterator[dict]`; `.inject(id, mode, severity)`; `.close(id)`

- [ ] Tests: `test_disconnect_frees_the_slot` (open and drop five in a row; the fifth succeeds), `test_fifth_live_session_is_rejected`, `test_injection_starts_next_frame_and_lasts_200`, `test_replay_needs_400_frames`, `test_slow_reader_keeps_queue_bounded`.
- [ ] Implement: each session holds one hybrid engine, one static baseline and one optional `Injector`. When the queue is full, pause the producer instead of dropping frames. Commit `feat: live sessions`.

### Task 5.4: HTTP API

**Files:** Create `api/schemas.py`, `api/app.py`; Test `tests/api/test_app.py`

- [ ] Tests: every §8 route's success shape; 404 for an unknown channel, session or result; 422 for speed 0 and 201; 503 naming the fixing command when a result file is missing; CORS rejects `http://evil.test`; result names outside the four allowed return 404, including `../`.
- [ ] Implement, commit `feat: SSE API`.

**Checkpoint 5.** Verify the tests, and with `curl -N` stream 300 frames and inject a drift. Report the fault matrix for hybrid and static, including the modes where static wins or hybrid fails. **STOP**.

---

## Milestone 6: Mission Control Console

Use the `frontend-design` skill for 6.1 and 6.3, and `dataviz` before any chart.

### Task 6.1: Shell and data layer

**Files:** Create `web/` with `create-next-app` (App Router, TypeScript, no Tailwind), `web/app/globals.css`, `web/app/layout.tsx`, `web/lib/api.ts`, `web/lib/useSession.ts`, `web/components/{TopBar,StatusState}.tsx`; Tests beside each file

**Interfaces – Produces:** types mirroring §8 (`FrameEvent`, `AlertEvent`, `ChannelInfo`, `ResultName`); `useSession() -> {status, frames: FrameBuffer, alerts, start, inject, stop}`; `FrameBuffer(capacity = 600)`

- [ ] Tests: the buffer keeps the newest 600 frames; the hook closes `EventSource` on unmount; a 503 shows the server's command text and no numbers.
- [ ] Implement with `NEXT_PUBLIC_API_URL`, default `http://127.0.0.1:8000`. Commit `feat: console shell`.

### Task 6.2: Strip chart

**Files:** Create `web/components/StripChart.tsx`, `web/lib/scale.ts`; Tests beside

**Interfaces – Produces:** `<StripChart frames domain series band commands events height />`

- [ ] Tests: missing predictions break the line instead of drawing zero; a flat signal gets a non-zero domain; an `aria-label` states the latest values.
- [ ] Implement as native SVG paths, one redraw per animation frame. Commit `feat: SVG strip chart`.

### Task 6.3: Live Flight Deck

**Files:** Create `web/app/page.tsx`, `web/components/{LayerPanel,AlertLog,Readouts,ChannelPicker}.tsx`; Tests beside

- [ ] Tests: warm-up shows `WARM-UP`, not a score; alarms show text as well as color; the picker marks each channel `DEV` or `HELD-OUT`; the demo-channel note is visible.
- [ ] Implement the §9 layout with autoplay. Commit `feat: flight deck`.

### Task 6.4: Fault and Spoofing Lab

**Files:** Create `web/app/lab/page.tsx`, `web/components/{InjectPanel,CompareLanes}.tsx`; Tests beside

- [ ] Tests: replay is disabled before 400 frames; both lanes share one time axis; an undetected fault reads `NOT DETECTED`.
- [ ] Implement, commit `feat: fault lab`.

### Task 6.5: Benchmark and Edge Lab

**Files:** Create `web/app/bench/page.tsx`, `web/components/{AblationTable,FaultMatrix,EdgeTable,ThreadSweep,Provenance}.tsx`; Tests beside

- [ ] Tests: changing the fixture JSON changes the rendered numbers; intervals are shown; the test-run count and reasons are shown; PA-F1 appears only in the footnote.
- [ ] Implement, commit `feat: benchmark lab`.

**Checkpoint 6.** Verify with `npm --prefix web run build` and tests. Then, in a real browser at 1280 px and 768 px, run all three views, inject all five faults, stop the API to see the disconnected state, and check for console errors. Share screenshots. **STOP**.

---

## Milestone 7: Release

### Task 7.1: Launchers

**Files:** Create `start.ps1`, `start.sh`, `tests/test_launcher.py`

- [ ] Implement §10. Check ports 8000 and 3000 first and name the process using one. Quote every path. Ctrl+C stops both servers.
- [ ] Verify from a fresh clone in a folder with a space in its name, and once with port 8000 occupied. Run `bash -n start.sh`, and state that it was not run on macOS or Linux unless it was.
- [ ] Commit `feat: one-command launchers`.

### Task 7.2: README and license

**Files:** Create `LICENSE`, `README.md`, `scripts/render_readme_tables.py`, `docs/media/`; Test `tests/test_readme.py`

- [ ] Test: regenerating the tables from `results/` leaves `README.md` unchanged, so its numbers cannot drift.
- [ ] Write the README per §10, with every limitation in §11, the threat model and the test-run count. Record the 60-second demo.
- [ ] Commit `docs: README and license`.

### Task 7.3: Final verification and publishing

- [ ] From a fresh clone: launcher, all tests, all three views.
- [ ] Search the git history for raw data, secrets and personal details.
- [ ] Ask the user for the repository name, visibility and explicit approval. Only then run `gh repo create` and push.
- [ ] Confirm the README and recording render on GitHub.

**Checkpoint 7.** Report the repository link and any known gaps. **STOP**.
