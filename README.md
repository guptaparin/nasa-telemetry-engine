# NASA Telemetry Anomaly Engine

Anomaly and sensor-spoofing detection on real NASA spacecraft telemetry, one frame at a time, in
fixed memory, on a CPU. A Python engine (guards, a statistical layer and a small TCN run with ONNX
Runtime), a FastAPI stream and a Next.js console.

![60-second recording of the console: live replay, injected faults, saved benchmarks](docs/media/demo.gif)

*A recording of the local console. A-4 is the demo channel, picked for clarity: it is one channel
and not representative. The tables below cover every held-out channel.*

<!-- BEGIN GENERATED: data_facts -->
NASA SMAP and MSL telemetry: 81 labeled channels (82 label rows), 104 labeled events, 196,321 train frames and 509,555 test frames.
<!-- END GENERATED: data_facts -->

## Headline

<!-- BEGIN GENERATED: headline -->
On 57 held-out channels with 74 labeled events, served hybrid engine against static limits:

- Event recall is **higher**: 0.730 against 0.419.
- Event precision is **lower**: 0.240 against 0.674.
- Event F1 is **lower**: 0.361 against 0.517.
- Injected frozen sensor: 0.817 detected against 0.010.
- False alarms on clean data are **higher**: 0.560 against 0.078 per 1,000 frames.
<!-- END GENERATED: headline -->

This is not a detector that wins everywhere. The engine finds more of the labeled events and
catches faults that limits cannot see, and it pays for that with many more false alarms. The
numbers below include where it fails.

## Quick start

You need Python 3.12 and Node 20.9 or newer. The first run installs packages and downloads the
dataset (about 9 MB), checked against SHA-256 hashes. No training is needed: the ONNX models,
scalers, tuned configuration and results are committed.

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

macOS or Linux (`start.sh` has only been syntax-checked; it has **not been run** on either):

```bash
./start.sh
```

The console opens at <http://localhost:3000>. Ctrl+C stops both servers. Both bind to this machine
only.

## Console

| | |
| --- | --- |
| **Flight Deck**: live replay with prediction, threshold band, per-layer scores and alerts | ![Flight Deck](docs/media/flight-deck.png) |
| **Fault Lab**: inject a fault and compare the hybrid engine with static limits | ![Fault and Spoofing Lab](docs/media/fault-lab.png) |
| **Bench**: ablation, fault matrix, edge benchmarks, provenance | ![Benchmark and Edge Lab](docs/media/bench.png) |

## Method

```
frame(seq, value, commands) ─► ring buffers ─┬─► L1 guards ─────────────┐
                                             ├─► L2 statistical ────────┼─► max score ≥ 1 ─► debounce ─► alarm + reasons
                                             └─► L3 TCN ─► dynamic ─────┘
                                                  (ONNX)   threshold
```

- **L1 guards**: limits learned from train for range, flatline, step size, missing response to a
  command, and near-duplicate replay. A guard abstains where train gives it no basis.
- **L2 statistical**: a slow level tracker for drift and bias, and a rolling robust z-score.
- **L3 forecaster**: one causal 1D-TCN per spacecraft (about 32k parameters) predicts the next
  value from the previous 128 values and the commands. A causal threshold in the style of
  [Telemanom](https://arxiv.org/abs/1802.04431) judges the smoothed error.
- Every score means the same thing (1 is the alarm limit), so every alarm has a reason.
- Scoring frame *t* uses nothing after *t*. Offline evaluation and the live API use the same
  `Engine` class.

**Protocol.** A frozen split, chosen by hashing channel names, gives 24 dev and 57 held-out
channels. Models and guard limits are fitted on unlabeled train streams of all channels.
Thresholds are tuned on dev labels only, under a budget for false alarms and alarm time. The
held-out channels are scored once. Two things were changed during dev tuning, before any held-out
stream was scored: the alarm-duty cap was raised from 5% to 7%, and the L2 limit grid was extended.
Two dev channels alarm on almost every frame under train-learned limits, so the looser cap flatters
dev recall for the variants that use those limits.
Point-adjusted F1 is not used to rank anything. Full definitions: [docs/design.md](docs/design.md).

## Results

### Detectors on held-out channels

<!-- BEGIN GENERATED: ablation -->
What it finds:

| Detector | Event recall | Precision | Event F1 | Range F1 | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Static limits | 0.419 [0.284, 0.551] | 0.674 | 0.517 [0.388, 0.655] | 0.267 [0.178, 0.353] | 0.244 [0.177, 0.319] |
| L1 guards only | 0.595 [0.446, 0.729] | 0.204 | 0.303 [0.175, 0.549] | 0.214 [0.133, 0.308] | 0.296 [0.228, 0.373] |
| L2 statistical only | 0.257 [0.164, 0.366] | 0.613 | 0.362 [0.242, 0.495] | 0.199 [0.114, 0.289] | 0.379 [0.300, 0.461] |
| Last-value forecaster + threshold | 0.608 [0.474, 0.734] | 0.290 | 0.393 [0.289, 0.556] | 0.188 [0.112, 0.253] | 0.413 [0.341, 0.483] |
| L3 TCN FP32 | 0.716 [0.582, 0.833] | 0.269 | 0.391 [0.275, 0.590] | 0.287 [0.210, 0.361] | 0.387 [0.312, 0.461] |
| L3 TCN INT8 | 0.635 [0.500, 0.761] | 0.305 | 0.412 [0.266, 0.647] | 0.279 [0.196, 0.364] | 0.387 [0.312, 0.460] |
| Hybrid FP32 (served) | 0.730 [0.621, 0.827] | 0.240 | 0.361 [0.216, 0.599] | 0.316 [0.196, 0.418] | 0.461 [0.380, 0.544] |
| Hybrid INT8 | 0.757 [0.652, 0.854] | 0.239 | 0.364 [0.221, 0.582] | 0.310 [0.199, 0.412] | 0.462 [0.382, 0.545] |

What it costs:

| Detector | False alarms / 1k | Alarm duty | Delay median / p90 (frames) |
| --- | --- | --- | --- |
| Static limits | 0.048 | 0.041 | 42 / 357 |
| L1 guards only | 0.554 | 0.059 | 44 / 217 |
| L2 statistical only | 0.039 | 0.039 | 52 / 406 |
| Last-value forecaster + threshold | 0.354 | 0.001 | 24 / 155 |
| L3 TCN FP32 | 0.464 | 0.041 | 25 / 198 |
| L3 TCN INT8 | 0.345 | 0.041 | 29 / 229 |
| Hybrid FP32 (served) | 0.551 | 0.059 | 42 / 208 |
| Hybrid INT8 | 0.574 | 0.058 | 38 / 218 |

Square brackets are 95% bootstrap intervals over channels. A random score would get a PR-AUC of about 0.127 (the prevalence). Delay counts detected events only, so read it beside recall. Dev budget: at most 1 false alarm per 1,000 nominal frames and 7% alarm duty.
<!-- END GENERATED: ablation -->

The served model was chosen on dev, not on this table.

### Does the TCN beat "predict the previous value"?

<!-- BEGIN GENERATED: versus_last_value -->
| TCN minus last-value | FP32 | INT8 |
| --- | --- | --- |
| Event recall | 0.108 [0.029, 0.200], clear | 0.027 [-0.043, 0.104], no clear difference |
| Event F1 | -0.002 [-0.145, 0.153], no clear difference | 0.019 [-0.170, 0.251], no clear difference |
| Range F1 | 0.100 [0.032, 0.177], clear | 0.091 [0.018, 0.166], clear |
| PR-AUC | -0.026 [-0.080, 0.032], no clear difference | -0.026 [-0.085, 0.033], no clear difference |
| False alarms / 1k | 0.110 [-0.194, 0.497], no clear difference | -0.010 [-0.383, 0.384], no clear difference |
| Alarm duty | 0.039 [0.012, 0.070], clear | 0.039 [0.012, 0.071], clear |
<!-- END GENERATED: versus_last_value -->

On some metrics yes, on others no difference can be shown, and the TCN spends more time in alarm.

### Where it works and where it does not

<!-- BEGIN GENERATED: breakdown -->
Recall / precision / alarm duty:

| Channels | Static limits | Last-value forecaster + threshold | Hybrid FP32 (served) |
| --- | --- | --- | --- |
| SMAP (38 channels, 48 events) | 0.396 / 1.000 / 0.028 | 0.583 / 0.304 / 0.001 | 0.729 / 0.186 / 0.047 |
| MSL (19 channels, 26 events) | 0.462 / 0.444 / 0.113 | 0.654 / 0.270 / 0.004 | 0.731 / 0.514 / 0.122 |
| Flat train (17 channels, 20 events) | 1.000 / 0.625 / 0.117 | 1.000 / 0.476 / 0.002 | 1.000 / 0.870 / 0.120 |
| Non-flat train (40 channels, 54 events) | 0.204 / 0.786 / 0.007 | 0.463 / 0.221 / 0.001 | 0.630 / 0.168 / 0.032 |

Event recall by anomaly class:

| Class | Static limits | Last-value forecaster + threshold | Hybrid FP32 (served) |
| --- | --- | --- | --- |
| Point (45 events) | 0.644 | 0.778 | 0.822 |
| Contextual (29 events) | 0.069 | 0.345 | 0.586 |

The served hybrid is in alarm more than half the time on C-2, P-15. Those channels hold 3 of the events, which count as detected.
<!-- END GENERATED: breakdown -->

### Fault and spoofing suite

Simulated faults are injected into label-free stretches of held-out channels. A fault counts as
detected only if an alarm fires at a frame where the clean copy of the same run is silent.

<!-- BEGIN GENERATED: fault_matrix -->
| Fault and severity | Hybrid detection rate | Static detection rate | Hybrid minus static | Median frames to detect, hybrid / static | Scored (no-op) |
| --- | --- | --- | --- | --- | --- |
| Gradual drift 2 | 0.596 [0.485, 0.702] | 0.608 [0.491, 0.719] | -0.012 [-0.064, 0.041] | 105 / 128 | 171 (0) |
| Gradual drift 5 | 0.912 [0.854, 0.965] | 0.901 [0.836, 0.959] | 0.012 [-0.018, 0.047] | 68 / 66 | 171 (0) |
| Gradual drift 10 | 0.977 [0.930, 1.000] | 0.947 [0.889, 0.988] | 0.029 [-0.006, 0.076] | 37 / 34 | 171 (0) |
| Frozen sensor | 0.817 [0.706, 0.925] | 0.010 [0.000, 0.031] | 0.808 [0.690, 0.920] | 29 / 44 | 104 (67) |
| Replay 0 | 0.646 [0.487, 0.787] | 0.035 [0.000, 0.097] | 0.611 [0.458, 0.755] | 67 / 18 | 113 (58) |
| Replay 0.05 | 0.340 [0.235, 0.439] | 0.027 [0.000, 0.072] | 0.313 [0.208, 0.415] | 65 / 50 | 147 (24) |
| Replay 0.2 | 0.257 [0.164, 0.357] | 0.018 [0.000, 0.053] | 0.240 [0.152, 0.345] | 39 / 57 | 171 (0) |
| Stealthy bias 0.5 | 0.035 [0.012, 0.070] | 0.000 [0.000, 0.000] | 0.035 [0.012, 0.070] | 82 / – | 171 (0) |
| Stealthy bias 1 | 0.304 [0.205, 0.404] | 0.000 [0.000, 0.000] | 0.304 [0.205, 0.404] | 4 / – | 171 (0) |
| Stealthy bias 2 | 0.684 [0.590, 0.778] | 0.000 [0.000, 0.000] | 0.684 [0.590, 0.778] | 4 / – | 171 (0) |
| Noise burst 1 | 0.901 [0.824, 0.965] | 0.918 [0.848, 0.977] | -0.018 [-0.105, 0.070] | 10 / 8 | 171 (0) |
| Noise burst 3 | 0.977 [0.930, 1.000] | 0.982 [0.947, 1.000] | -0.006 [-0.018, 0.000] | 5 / 1 | 171 (0) |
| Noise burst 6 | 0.982 [0.947, 1.000] | 0.982 [0.947, 1.000] | 0.000 [0.000, 0.000] | 4 / 0 | 171 (0) |

False alarms on the clean copies:

| System | False alarms / 1k | Alarm duty |
| --- | --- | --- |
| Hybrid | 0.560 [0.167, 1.211] | 0.027 |
| Static | 0.078 [0.000, 0.223] | 0.017 |

The replay guard is eligible on 35 of 57 test channels and abstains on the rest.
<!-- END GENERATED: fault_matrix -->

Read this with the false alarms in view. Weak spots are small stealthy bias, mild drift on channels
that are not flat, and replay where the guard abstains. On noise bursts static limits are at least
as fast. The console's live time-to-detect has no clean copy to compare with, so it is not this
score.

### Edge benchmarks

<!-- BEGIN GENERATED: edge -->
| Model | File (KB) | Validation Huber | Model only p50 / p95 / p99 (ms) | Full engine p50 / p95 / p99 (ms) | Memory added (MB) | Engine state (bytes per channel) |
| --- | --- | --- | --- | --- | --- | --- |
| SMAP FP32 | 169 | 0.0710 | 0.142 / 0.205 / 0.312 | 0.190 / 0.293 / 0.492 | 8.2 | 95,100 |
| SMAP INT8 | 78 | 0.0773 | 0.145 / 0.217 / 0.335 | 0.201 / 0.325 / 0.512 | 7.5 | 111,484 |
| MSL FP32 | 173 | 0.2631 | 0.149 / 0.221 / 0.327 | 0.195 / 0.301 / 0.505 | 8.3 | 126,006 |
| MSL INT8 | 79 | 0.3278 | 0.154 / 0.212 / 0.314 | 0.205 / 0.326 / 0.548 | 9.6 | 142,390 |

Full-engine p95 (ms) by ONNX intra-op threads:

| Model | 1 | 2 | 4 | 8 | 14 |
| --- | --- | --- | --- | --- | --- |
| SMAP FP32 | 0.293 | 0.287 | 0.246 | 0.239 | 0.260 |
| SMAP INT8 | 0.325 | 0.358 | 0.352 | 0.423 | 0.652 |
| MSL FP32 | 0.301 | 0.282 | 0.249 | 0.244 | 0.260 |
| MSL INT8 | 0.326 | 0.363 | 0.376 | 0.430 | 0.718 |

Intel(R) Core(TM) Ultra 5 225H, Windows-11-10.0.26300-SP0, on AC power, ONNX Runtime 1.32.0. 10,000 timed frames after 1,000 warm-up frames, median of 5 repeats. Budget: p95 under 5 ms.
<!-- END GENERATED: edge -->

INT8 halves the file size, is **not faster** on a model this small, and forecasts less accurately
than FP32. Memory is measured in a fresh process per configuration.

## Threat model

**Assumed attacker:** can replace or alter the telemetry values the engine receives. Command
traffic is real and continues.

**In scope:** frozen sensors, gradual drift, constant bias inside the normal range, noise bursts,
and replay of an earlier nominal window.

**Known blind spots:**

- replayed windows older than 2048 frames;
- replays with added noise above the match tolerance (a tenth of the channel's scale);
- naturally repetitive or flat channels, where the replay detector abstains;
- an attacker who also replays or forges the commands;
- an attacker who controls the model files, the configuration or the machine.

The API has no authentication. It listens on 127.0.0.1 and is meant for one person's machine, not
for a network. Nothing here is flight-qualified.

## Limitations

<!-- BEGIN GENERATED: limitations -->
1. Upstream values were scaled to [-1, 1] with **test-set** minimum and maximum, so train values can leave that range (largest: 4.16). This cannot be undone, and physical units are not available.
2. SMAP/MSL labels are known to be debatable, and some events are trivially easy.
3. 24 of 81 channels have flat training data.
4. 57 test channels give wide confidence intervals.
5. Every labeled channel has at least one event, so false-alarm rates come from nominal stretches of anomalous channels.
6. Injected faults are simulations, not recorded attacks.
7. Replay detection has blind spots: see the threat model above.
8. Latency is measured on a laptop, not on flight or embedded hardware.
9. A permanent shift in a channel's forecast-error level keeps the forecaster layer in alarm until the stream restarts, because errors above the limit never enter the threshold history. The alarm-duty cap limits this on dev only.
<!-- END GENERATED: limitations -->

## Test runs

<!-- BEGIN GENERATED: ledger -->
The held-out channels have **2 logged test runs** ([results/test_runs.jsonl](results/test_runs.jsonl)).

| Kind | Run | Time (UTC) | Commit | Config | Reason |
| --- | --- | --- | --- | --- | --- |
| eval | 1 | 2026-12-28T07:26:23+00:00 | `2c15970` | `bfb9e17012c3` | first run |
| campaign | 1 | 2026-12-28T07:46:47+00:00 | `20631b9` | `bfb9e17012c3` | first run |
<!-- END GENERATED: ledger -->

A second run of either kind needs a written reason and appends a line; no line is ever edited. The
console replays held-out channels, but nothing is tuned from that.

## Reproduce

In PowerShell, from a clone (on macOS or Linux use `.venv/bin/python`). This installs the training
and test tools too, including PyTorch.

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.lock.txt
```

```powershell
.venv\Scripts\python -m pip install --no-deps -e .
```

```powershell
.venv\Scripts\python -m telemetry_engine.data.download
```

```powershell
.venv\Scripts\python -m pytest -n 4
```

```powershell
npm --prefix web ci
```

```powershell
npm --prefix web test
```

The web tests need Node 22.12 or newer. The pipeline, in order, is `train.fit`, `train.export`,
`eval.tune`, `bench.latency --scope model`, `bench.latency --scope engine`, `eval.tune --serve`,
`eval.run_test` and `faults.campaign`, each run as `python -m telemetry_engine.<name>`. These
overwrite committed files. `eval.run_test --dry-run` and `faults.campaign --dry-run` score dev
channels only and log nothing. Run latency benchmarks with nothing else running.

After a result file changes, rebuild the tables with `python scripts/render_readme_tables.py`;
a test fails if they differ.

## Credits and license

Data: SMAP and MSL telemetry and anomaly labels released by NASA JPL with Hundman et al.,
*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018. The
data is downloaded from the [`appleparan/telemanom`](https://huggingface.co/datasets/appleparan/telemanom)
mirror and is not redistributed here. This project is not affiliated with or endorsed by NASA.

Code: [MIT](LICENSE) © 2026 Parin Gupta.
