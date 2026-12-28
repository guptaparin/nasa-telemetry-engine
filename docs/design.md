# NASA Spacecraft Telemetry Anomaly Engine + Sensor-Spoofing Suite: Design

Status: draft for review, 2026-12-28. No code exists yet.
Items marked **(call)** are choices made while writing this document, not decisions the owner made.

## 1. Intent

A portfolio project for AI/ML Systems, Edge Computing and Aerospace/Embedded roles. It detects anomalies in real spacecraft telemetry one frame at a time, in fixed memory, on a CPU, and shows what the layered engine catches that static limits miss.

**Goals**
- A streaming engine that is causal, bounded in memory, and under 5 ms per frame at p95 on an Intel Core Ultra 225H.
- Results a skeptical reviewer can reproduce and cannot easily fault.
- A console that makes the point in a 60-second local demo.

**Non-goals:** public hosting, GPU support, multi-user auth, flight-qualified software, beating published SMAP/MSL scores.

**Anti-goals (failure even if it runs):** any hardcoded or invented metric, any threshold influenced by a test channel, point-adjusted F1 as a headline, a demo that silently falls back to synthetic data.

## 2. Dataset facts

Checked on 2026-12-28 from the label file, mirror listings and Hugging Face column statistics. Milestone 1 re-derives all of them from the downloaded files.

| Fact | Value |
|---|---|
| Label rows / labeled channels | 82 rows, **81 unique channels** (54 SMAP, 27 MSL) |
| Duplicate | P-2 listed twice: `[5350, 6575]` and `[5300, 6420]`, merged to `[5300, 6575]` |
| Unlabeled | T-10 has data but no labels, and is excluded everywhere |
| Events after the merge | 104 (68 SMAP, 36 MSL), 11 to 4,218 frames long |
| Frames (81 channels) | 196,321 train, 509,555 test |
| Columns | 1 telemetry value + 24 command flags (SMAP) or 54 (MSL) |
| Shortest train streams | D-12: 312 frames, T-9: 439, A-6: 682 |
| Flat train channels (std < 0.01) | **24 of 81**: 16 constant + 8 near-constant (17 SMAP, 7 MSL) |
| Longest label-free test run under 1,000 frames | T-9 (780), T-8 (870), S-2 (916), D-16 (940) |

**Upstream scaling leak.** The mirror's dataset card says values were scaled to [-1, 1] using the *test-set* min and max. This is consistent with train values reaching 4.16 (F-5). It cannot be undone, so the README discloses it. Physical units are not available either, so the "physical bounds" guard means limits learned from train.

**Wording rule.** Say "81 labeled channels (82 label rows)" in the README, console and résumé.

### 2.1 Source and integrity
- **Primary:** Hugging Face `appleparan/telemanom`, revision `2d22e1061be83a88b7b9e48df35163d5147adc9d`, Parquet files (about 9 MB).
- **Fallback:** `imperial-qore/TranAD`, commit `7ffb98d0c18189cc3d9ab732b4cb0278200a0af0`, `data/SMAP_MSL` (about 173 MB), by partial sparse `git clone`. `raw.githubusercontent.com` reset the connection on the target laptop, so nothing depends on it.
- `labeled_anomalies.csv` SHA-256: `057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539`, identical in both mirrors and NASA's repository.
- The committed `data/manifest.json` holds two hashes per stream: `file_sha256` for the Parquet file, and `array_sha256` over the decoded little-endian float64 array. The second lets the fallback be checked against the same manifest.
- Any mismatch is a hard error. There is no fallback to generated data. Raw data stays gitignored.

## 3. Owner decisions

| # | Question | Decision |
|---|---|---|
| 1 | Forecaster | One shared TCN per spacecraft, per-channel scaling |
| 2 | Held-out meaning | Train on every channel's unlabeled train stream; tune on dev labels only |
| 3 | Flat channels | Included in the headline, with a flat/non-flat breakdown |
| 4 | Tuning objective | Best event recall within 1 false-alarm event per 1,000 nominal steps |
| 5 | Replay attacker | Controls telemetry only; live commands continue |
| 6 | Injection site | Label-free stretches of the 57 test channels |
| 7 | Console | 60-second local recruiter demo plus a README recording |

### Approaches considered
- **Shared model per spacecraft (chosen).** Two small artifacts, and flat channels benefit from the others. It may fit unusual channels less well.
- **One model per channel.** Closest to Telemanom, but 81 models to train and ship, and 24 of them would have almost nothing to learn.
- **One model for both spacecraft.** One artifact, but it pads unrelated command sets together for no clear gain.

## 4. Evaluation protocol

### 4.1 Split
Stratify by spacecraft × flat/non-flat train. Within each stratum, sort by `sha256("telemetry-split-v1:" + chan_id)` and take the first *n* as dev. No label information is used.

| Stratum | Channels | Dev | Test |
|---|---|---|---|
| SMAP non-flat | 37 | 11 | 26 |
| SMAP flat | 17 | 5 | 12 |
| MSL non-flat | 20 | 6 | 14 |
| MSL flat | 7 | 2 | 5 |
| **Total** | **81** | **24** | **57** |

The result is committed as `data/split.json` before any training, and is never regenerated.

### 4.2 What each stage may read

| Stage | Train streams | Dev test streams + labels | Test-channel test streams + labels |
|---|---|---|---|
| Scaling, guard limits, model fitting, INT8 calibration | all 81 | no | no |
| Threshold and margin tuning | all 81 | yes | no |
| Final evaluation, fault campaign | – | – | yes, once |

The loader enforces this. Loading a test-channel test stream requires an explicit `Access.FINAL_EVAL` token, and a test asserts that the training and tuning modules never use it. The console may replay test channels, but it feeds nothing back into tuning.

### 4.3 Evaluate once
The final evaluation runs only from a clean git tree with a committed `artifacts/tuned_config.json`. Every run appends its commit, config hash and time to the committed `results/test_runs.jsonl`. A second run needs `--rerun-reason "..."`, and the console and README show the run count and reasons.

### 4.4 Metrics
An alarm event is a run of alarm frames, with gaps of 10 frames or fewer merged **(call)**.

- **Event recall, precision, F1:** a true event is detected if any alarm event overlaps it. An alarm event overlapping no true event is a false alarm.
- **Range-based F1** (Tatbul et al. 2018): α = 0, flat positional bias, reciprocal cardinality **(call)**. It penalizes the long, vague alarms that event F1 forgives.
- **Point-wise PR-AUC** (average precision): macro mean over channels, shown beside prevalence, which is what a random score would get.
- **Detection delay:** frames from event start to the first alarm frame inside it; median and p90 over detected events, always shown with recall.
- **False alarms per 1,000 nominal steps**, plus **alarm duty**: the fraction of nominal frames in alarm.
- 95% intervals from 1,000 bootstrap resamples over channels.
- Breakdowns: spacecraft, flat/non-flat, point/contextual.
- PA-F1 appears only as a footnote labeled "legacy, inflated; do not compare".

**Why alarm duty is also capped (call).** One alarm that never clears counts as a single false alarm. Tuning therefore also requires alarm duty of at most 7% on dev.

**Changed during dev tuning (2026-12-28, before any test stream was scored).** The cap was 5%. On dev channels D-5 and M-6 the test stream sits far from a constant train stream, so train-learned limits alarm on almost every frame: the bounds guard alone had 6.3% duty, which disqualified static limits, L1, both forecasters and both hybrids. The cap is now 7%. The cost: an alarm that is always on counts as detecting the events of those two channels, so dev recall of the affected variants is flattered.

The budget is a dev-set constraint. If the test channels exceed it, that is reported as a finding and not retuned.

### 4.5 Ablation
Each row is tuned on dev by itself under the same budget, and all are scored in the same test run:
static limits · L1 only · L2 only · last-value forecaster + dynamic threshold · L3 FP32 · L3 INT8 · hybrid FP32 · hybrid INT8.

The last-value row matters: if the TCN cannot beat "predict the previous value", the project says so.

## 5. Engine

```
frame(seq, value, cmd[]) ─► ring buffers ─┬─► L1 guards ──────────┐
                                          ├─► L2 statistical ─────┼─► max(score) ≥ 1 ─► debounce ─► alarm + reasons
                                          └─► L3 TCN ─► dynamic ──┘
                                               (ONNX)   threshold
```

Every layer outputs a score where 1.0 is its alarm limit. The fused score is the maximum, so the reason for each alarm is always known. Offline evaluation and the live API use the same `Engine` class; only the prediction source differs (precomputed or ONNX), and a parity test covers both.

**Scaling (train only).** `center` = median. `scale` = IQR/1.349 if above the floor, else std if above the floor, else the floor. The floor is 0.05 **(call)**, 2.5% of the nominal range. Model inputs are clipped to ±10; residuals are not.

**Fixed memory.** All buffers are allocated at start: 2,048 values, 128 command rows, 2,048 replay counters, and the error history. Nothing grows with stream length.

**Bad input.** NaN or infinite values raise an `invalid_value` alarm and are replaced by the last good value inside the buffers. A sequence gap raises `sequence_gap`; a gap over 128 frames restarts warm-up. L3 stays silent for its first 128 frames, and the console shows this.

### 5.1 L1 deterministic guards
All limits are learned from train.

| Guard | Rule |
|---|---|
| Bounds | Outside train min/max, widened by margin × scale |
| Flatline | Unchanged for longer than margin × the longest train run; off for flat channels |
| Slew | Step larger than margin × the largest train step |
| Command-response | A command that produced a response within 10 frames in ≥ 90% of at least 5 train activations now produces none, twice in a row |
| Replay | See 5.2 |

Margins are chosen from {1.0, 1.25, 1.5, 2, 3, 5}. Each guard gets the *smallest* margin that costs at most 0.1 false-alarm events per 1,000 steps on dev **(call)**. A guard that cannot meet this is disabled and reported. This rule is needed because dev labels contain no replay attacks, so tuning for recall would simply switch the replay guard off.

A guard abstains on channels where train gives it no basis. The number of eligible channels per guard is published.

### 5.2 Replay detection
Threat: the attacker replaces telemetry with an earlier nominal window while real commands continue.

1. **Near-duplicate matching.** For every lag from 64 to 2,047, keep a counter of consecutive frames where `|x[t] − x[t−lag]| ≤ tolerance` (0.1 × scale). It is one vectorized update per frame. Alarm when a run exceeds margin × the longest natural run in train, is at least 64 frames, and contains at least 5 value changes.
2. **Command-response mismatch.** Replayed telemetry does not respond to live commands (guard above).

**Known blind spots:** windows older than 2,048 frames, replays with noise above the tolerance, naturally repetitive or flat channels (the detector abstains), and attackers who also replay commands.

### 5.3 L2 statistical baseline
- **Level:** `|EWMA(x) − train median| / scale`, for slow drift and bias.
- **Rolling robust z:** `|x − median₂₅₆| / max(1.4826·MAD₂₅₆, 0.05)`, for local outliers.

Each is divided by its tuned limit; the L2 score is the larger.

### 5.4 L3 forecaster
- Causal 1D-TCN: 32 hidden channels, 5 residual blocks, dilations 1–16, kernel 3, two convolutions per block, ReLU. Receptive field 125 frames, input window 128, about 32,000 parameters.
- Predicts the value at *t* from the previous 128 values and the commands up to and including *t*, which arrive in the same frame.
- Trained with Huber loss on scaled values. The last 20% of each train stream is for early stopping. Each channel contributes at most 512 windows per epoch, so long channels do not dominate.
- Exported to ONNX FP32, then statically quantized to INT8 (QDQ, per-channel weights) with calibration windows from train.
- PyTorch is a training dependency only. The runtime needs ONNX Runtime and NumPy.

**Expected weakness.** One-step forecasters can learn to follow the signal, which hides slow drift and small bias. L2's level tracker exists for this, and the ablation will show whether it works.

### 5.5 Nonparametric dynamic threshold
Inspired by Telemanom, but causal:
1. Smooth the scaled residual with an EWMA.
2. Over the last H smoothed errors, excluding the current frame, evaluate `ε = mean + z·std` for z from the tuned floor to 12 in steps of 0.5 **(call)**. Pick the z that maximizes `(Δmean/mean + Δstd/std) / (n_anomalous + n_sequences²)`. If no error exceeds any candidate, use the floor z.
3. Clamp ε to a tuned minimum, so near-zero variance on flat channels cannot raise alarms by itself.
4. Recompute every 8 frames. Errors above ε are left out of the history, so an ongoing anomaly does not raise its own threshold. (Clipping them to ε, the earlier rule, did not achieve this: in simulation the limit grew more than 100-fold during a long anomaly.) The trade-off is in §11.

The history is seeded from residuals on the last 20% of train. Telemanom's retrospective pruning step is replaced by a debounce, because pruning needs future data.

### 5.6 Tuning grid

| Parameter | Values |
|---|---|
| L2 EWMA weight | 0.02, 0.1 |
| L2 level limit and rolling limit | 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128 (each) |
| L3 smoothing | 0.1, 0.3 |
| L3 history H | 512, 1024, 2048 |
| L3 floor z | 3, 4, 6, 8, 10, 12 |
| L3 minimum ε (scale units) | 0.5, 1, 2, 4 |
| Debounce (consecutive frames) | 1, 3, 5 |

**Changed during dev tuning (2026-12-28).** The L2 limits stopped at 16, where every setting still raised about 2.4 false alarms per 1,000 steps on dev. Values from 24 to 128 were added so that L2 had a chance to meet the budget.

L1 margins are fixed first. L2 and L3 are searched separately, then the best 10 of each are combined. Ties go to fewer false alarms, then lower delay.

## 6. Fault and spoofing suite

**Site.** The longest label-free run in each test channel's test stream, trimmed 25 frames from any label and capped at 3,000 frames. At least 384 frames precede the fault, the fault lasts 200, and 100 follow. The total of 684 fits even T-9.

| Mode | Injection | Severities |
|---|---|---|
| Gradual drift | Linear ramp to k × scale | 2, 5, 10 |
| Frozen sensor | Holds the last value | one level |
| Replay | Earlier window at a lag of 200 or more, plus noise σ × scale | 0, 0.05, 0.2 |
| Stealthy bias | Constant k × scale, clipped to stay inside the static baseline's limits | 0.5, 1, 2 |
| Impulse / noise burst | Gaussian σ = k × scale, plus 5 impulses of 3k × scale | 1, 3, 6 |

**Scoring is paired.** The engine runs on both the clean and the injected copy. A fault is detected only if an alarm fires during the fault at a frame where the clean copy is silent. Time-to-detect counts from onset. False alarms come from the clean copy.

**No-op injections.** Freezing or replaying a constant signal changes nothing. If fewer than 5% of fault frames change by more than 0.1 × scale, the injection is excluded from the detection rate and counted openly.

**Baseline fairness.** Static-only uses train min/max with a margin tuned on dev under the same budget. By construction it cannot see stealthy bias, and the console says so.

Three seeded onsets per channel, mode and severity, with the frozen M4 config. The campaign uses the run ledger from 4.3, counted separately from the main evaluation.

## 7. Edge benchmarks
- FP32 vs INT8: accuracy (ablation rows), output difference, file size in KB, memory.
- Latency p50/p95/p99 for the model alone and for the full engine, over 10,000 frames after 1,000 warm-up frames.
- ONNX intra-op threads 1, 2, 4, 8, 14; inter-op 1. Five repeats in shuffled order, reporting the median and range, because Windows moves work between performance and efficiency cores.
- Memory is measured in a fresh process per configuration. Engine state is also counted in bytes per channel.
- Benchmarks run alone and never beside tests or training. Results record the CPU, OS, power mode and library versions.
- INT8 may be no faster than FP32 on a model this small. The result is published either way, and the served model is whichever has the lower p95 without losing dev recall.

## 8. API

FastAPI on `127.0.0.1:8000`. CORS allows only `http://localhost:3000` and `http://127.0.0.1:3000`.

| Route | Purpose |
|---|---|
| `GET /api/health` | Model, data and config status |
| `GET /api/channels` | Channels with spacecraft, split, flat flag, length, events |
| `POST /api/sessions` | `{channel, start, speed}` → `{session_id}` |
| `GET /api/sessions/{id}/events` | SSE stream |
| `POST /api/sessions/{id}/inject` | `{mode, severity}`, starts at the next frame for 200 frames |
| `DELETE /api/sessions/{id}` | Stop |
| `GET /api/results/{name}` | Saved JSON: `test_eval`, `fault_campaign`, `edge_bench`, `provenance` |

SSE events: `status`, `frame`, `alert`, `end`. A `frame` carries sequence, value, clean value, prediction, band low/high, active commands, per-layer scores, hybrid alarm, static alarm, true label, fault state and measured engine step time. Every session runs both engines, so the comparison is always live.

At most 4 sessions, 1–200 frames per second, closed after 60 seconds without a reader. Missing data, models or results return a 503 naming the command that creates them, never placeholder numbers.

## 9. Mission Control Console

Next.js 16 in `web/`, plain CSS variables, self-hosted mono font, native SVG charts, no chart library.

**Look:** near-black graphite, 1px rules instead of cards, no shadows, gradients or rounded panels. Color carries meaning only: one color each for actual, predicted, caution and alarm, always paired with a text label.

```
┌ TELEMETRY ENGINE ── FLIGHT DECK │ FAULT LAB │ BENCH ───── P-1 SMAP HELD-OUT ── 50 Hz ┐
│ ACTUAL ── PREDICTED ┄┄ BAND ░░                                      SEQ 002143       │
│      ░░░░░░╱╲░░░░░░░░░░░░░░░░░░░░                                   VALUE   +0.4127  │
│ ────╱╲────╱  ╲────────╱╲─────────                                   PRED    +0.4011  │
│      ░░░░░░░░░░░░░░░░░░░░░░░░░░░░                                   LATENCY  (live)  │
│ CMD  ▏   ▏▏      ▏        ▏                                                          │
├ LAYERS ───────────────────────────┬ ALERT LOG ───────────────────────────────────────┤
│ L1 GUARDS    NOMINAL       0.31   │ 002143  L3  FORECAST   score 1.42                │
│ L2 STAT      NOMINAL       0.55   │ 002097  L1  SLEW       score 1.10                │
│ L3 FORECAST  ALARM         1.42   │                                                  │
└───────────────────────────────────┴──────────────────────────────────────────────────┘
```
Numbers in the sketch are illustrative, not results.

- **Live Flight Deck (`/`)** autoplays a held-out channel shortly before a labeled event. The screen notes that the demo channel was picked for clarity.
- **Fault & Spoofing Lab (`/lab`)** has five injection buttons with a severity selector, and Hybrid and Static-Only lanes on a shared time axis, each with its own time-to-detect. Replay stays disabled until 400 frames of history exist.
- **Benchmark & Edge Lab (`/bench`)** shows the ablation, breakdowns, fault matrix, FP32/INT8 table, thread sweep, provenance hashes and test-run ledger, all from saved JSON.

Every view has explicit loading, disconnected and missing-artifact states. It supports keyboard use, visible focus and reduced motion. The layout targets 1280 px and wider, and remains readable at 768 px.

## 10. Release
- `start.ps1` / `start.sh`: check Python 3.12 and Node, create the environment, download and verify data, build the console, start both servers, open the browser, and stop both on exit.
- ONNX models, scalers, tuned config and result JSON are committed, so the demo works without training. Data is still downloaded.
- README: results with intervals, method, threat model, limitations, reproduction steps, demo recording.
- MIT license (Parin Gupta) for the code. NASA data is not redistributed; the README credits NASA JPL and Hundman et al. 2018.

## 11. Limitations to publish
1. Upstream values were scaled with test-set statistics.
2. SMAP/MSL labels are known to be debatable, and some events are trivially easy.
3. 24 of 81 channels have flat training data.
4. 57 test channels give wide confidence intervals.
5. Every labeled channel contains at least one event, so false-alarm rates come from nominal stretches of anomalous channels.
6. Injected faults are simulations, not recorded attacks.
7. The replay blind spots in 5.2.
8. Latency is measured on a laptop, not flight or embedded hardware.
9. A permanent shift in a channel's forecast-error level keeps the forecaster layer in alarm until the stream restarts, because errors above the limit never enter the threshold history (5.5). The alarm-duty cap limits this on dev only.

## 12. Risks

| Risk | Response |
|---|---|
| Few channels show a learnable command response | Publish the eligible count; replay detection then rests on duplicate matching |
| The TCN does not beat the last-value forecaster | Report it; no extra tuning after the test run |
| The false-alarm budget is unreachable for a layer | That layer is disabled and reported |
| Mirrors disagree | Stop and report before training |
| Training is too slow on CPU | Reduce windows per epoch, using validation loss only |
