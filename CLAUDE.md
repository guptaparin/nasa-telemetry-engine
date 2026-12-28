# NASA Telemetry Anomaly Engine

Streaming anomaly and spoofing detection on real NASA SMAP/MSL telemetry: Python engine (ONNX Runtime), FastAPI with SSE, Next.js 16 console. Portfolio project by Parin Gupta.

- Design and definitions: `docs/design.md`
- Tasks and checkpoints: `docs/plan.md`

If code and design disagree, stop and ask. Do not quietly change either.

## Status

| Milestone | State |
|---|---|
| 1. Data foundation | done, 2026-12-28 |
| 2. Streaming core, L1, L2 | done, 2026-12-28 |
| 3. Forecaster and ONNX | done, 2026-12-28 |
| 4. Threshold, tuning, test evaluation | done, 2026-12-28 |
| 5. Fault suite and API | done, 2026-12-28 |
| 6. Mission Control Console | done, 2026-12-28 |
| 7. Release | done, 2026-12-28 |

## Checkpoint rule

At the end of each milestone: run its verification, commit, update the table above and "Learned so far", commit that, report results, then **STOP**. Do not start the next milestone until the user says so.

## Non-negotiable

1. **No invented numbers.** Every metric in the UI, README or docs comes from a file in `results/`. If the file is missing, show an error, never a placeholder.
2. **No synthetic fallback data.** Small synthetic arrays are allowed in unit tests only.
3. **Test channels are untouchable before the final evaluation.** Only `eval/run_test.py`, `faults/campaign.py` and the API may use `Access.FINAL_EVAL`. Nothing learned from a test channel changes a threshold, margin or model.
4. **`data/split.json` is frozen** once committed.
5. **Test runs are logged** in `results/test_runs.jsonl`. Never edit or delete a line.
6. **No point-adjusted F1** except the labeled legacy footnote.
7. **Everything is causal.** Scoring frame *t* uses nothing after *t*.
8. **Bad results get reported**, including INT8 being slower or the TCN losing to the last-value baseline.
9. **Never commit raw data.**

## Facts that are easy to get wrong

- 81 labeled channels, not 82: P-2 has two label rows, merged to `[5300, 6575]`. T-10 has no labels and is excluded.
- 24 of 81 channels have flat train data (std < 0.01). They count in the headline.
- Upstream values were scaled using test-set min/max, so train values can exceed [-1, 1]. Do not "fix" or clip the stored data.
- SMAP has 24 command columns and MSL has 54. Each has its own model.
- `raw.githubusercontent.com` resets connections on this laptop. Use Hugging Face, or git for the fallback.

## Environment

- Windows 11, Intel Core Ultra 225H, 14 threads, CPU only. PowerShell is the main shell.
- Python 3.12 with `venv` and `pip` (no `uv`); Node 24 with `npm` (no `pnpm`).
- PyTorch belongs to the `train` extra. Runtime code must not import it.
- Split per-channel work across at most 6 processes. Run backend and frontend tests at the same time.
- Run latency benchmarks alone, with nothing else running.

## Commands

Confirmed: the download, `pytest` and `ruff` lines (M1), the stream check (M2, run it alone), training, export and the model benchmark (M3, run the benchmark alone), tuning, the engine benchmark and the dry run (M4), and the campaign dry run and the API (M5). `eval.run_test` and `faults.campaign` without `--dry-run` have each run once; another run needs `--rerun-reason` and is a last resort. The `npm` lines are confirmed (M6) and `start.ps1` (M7). `start.sh` has never run on Linux or macOS. After a result file changes, run `python scripts/render_readme_tables.py`. The console is at http://localhost:3000. Tests need the downloaded data.

```powershell
.venv\Scripts\python -m telemetry_engine.data.download
.venv\Scripts\python -m pytest -n 4
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m telemetry_engine.eval.smoke
.venv\Scripts\python -m telemetry_engine.train.fit
.venv\Scripts\python -m telemetry_engine.train.export
.venv\Scripts\python -m telemetry_engine.bench.latency --scope model
.venv\Scripts\python -m telemetry_engine.eval.tune
.venv\Scripts\python -m telemetry_engine.bench.latency --scope engine
.venv\Scripts\python -m telemetry_engine.eval.tune --serve
.venv\Scripts\python -m telemetry_engine.eval.run_test --dry-run
.venv\Scripts\python -m telemetry_engine.faults.campaign --dry-run
.venv\Scripts\python -m telemetry_engine.api.app
npm --prefix web test
npm --prefix web run build
npm --prefix web run dev
.\start.ps1
```

## Learned so far

Add short, dated entries at each checkpoint.

- 2026-12-28 (M1): Every design §2 fact re-derived and matched (`results/data_audit.json`).
- 2026-12-28 (M1): The TranAD fallback matched all 162 stream array hashes in `data/manifest.json`.
- 2026-12-28 (M1): Hugging Face publishes SHA-256 only for LFS files, so the label CSV is checked against the hash pinned in design §2.1.
- 2026-12-28 (M1): `audit.py` takes test frame counts from the label file's `num_values` (a test proves they match), so it opens no test stream.
- 2026-12-28 (M1): Under `Access.TRAIN`, `events` and `classes` are `None` too. They are test labels.
- 2026-12-28 (M2): Command-response is eligible on 10 of 24 dev channels (24 of 81), replay on 15 of 24 (50 of 81). Source: `results/stream_smoke.json`.
- 2026-12-28 (M2): L1 + L2 processed 26,653 frames per second on the dev test streams, one process, untuned settings. This is not a p95 latency.
- 2026-12-28 (M2): Choices the design left open: the command guard alarms at 2 x margin misses and holds 10 frames; replay also abstains on flat train; rolling z uses the previous 256 values and needs 64; the static baseline has no debounce.
- 2026-12-28 (M2): The engine refuses `l3` layers until Task 4.3, which also adds the predictor's value and command rings.
- 2026-12-28 (M3): Training window cap is 320, not 512: 512 projected 18.1 min for 40 epochs of both models. Actual training took 13.3 min. Source: `results/training.json`.
- 2026-12-28 (M3): Both models ran all 40 epochs, with the best at epoch 38 (SMAP) and 39 (MSL, counting from 0), so neither had stopped improving.
- 2026-12-28 (M3): Validation Huber, TCN vs last-value: SMAP 0.0710 vs 0.1161, MSL 0.2631 vs 0.2708. Per channel the TCN wins on only 25 of 54 and 7 of 27. The same validation windows chose the epoch.
- 2026-12-28 (M3): INT8 is less accurate than FP32: validation Huber 0.0773 vs 0.0710 (SMAP) and 0.3278 vs 0.2631 (MSL, worse than last-value). Source: `results/onnx_export.json`. The large MSL gaps are in D-15, F-7, F-8 and M-2, which have large scaled values; fixed activation ranges are the likely cause.
- 2026-12-28 (M3): INT8 is half the file size but not faster: about equal to FP32 at 1 thread and slower at 2 or more. Source: `results/edge_bench.json`.
- 2026-12-28 (M3): Choices the design left open: predictors take scaled values and clip inputs themselves; targets are not clipped; the benchmark times input assembly plus inference; `--scope engine` is refused until Task 4.3.
- 2026-12-28 (M4): The test evaluation has run once (`results/test_runs.jsonl`, run 1). Nothing was tuned afterwards. Source for the numbers below: `results/test_eval.json`, 57 channels, 74 events.
- 2026-12-28 (M4): Event recall / F1 on test: static 0.419 / 0.517, last-value 0.608 / 0.393, L3 FP32 0.716 / 0.391, hybrid FP32 (served) 0.730 / 0.361. The hybrid finds more events than static limits but is far less precise (0.240 vs 0.674).
- 2026-12-28 (M4): TCN FP32 vs last-value: recall +0.108 [0.029, 0.200] and range F1 +0.100 [0.032, 0.177]; event F1 and PR-AUC show no difference; alarm duty is higher (0.041 vs 0.001). INT8 recall does not differ from last-value.
- 2026-12-28 (M4): Every variant held both budgets on pooled test data. MSL and flat channels alone exceed 7% duty for most variants, and C-2 and P-15 are in alarm more than half the time for several.
- 2026-12-28 (M4): Seven of the 8 variants detect all 20 events on flat-train channels (L2 detects 13). On non-flat channels: static 11 of 54, hybrid FP32 34 of 54.
- 2026-12-28 (M4): Changed on dev only, before the test run (design 4.4, 5.5, 5.6): errors above the threshold are left out of its history; the alarm-duty cap went from 5% to 7% (D-5 and M-6 alarm on almost every frame); the L2 limit grid was extended to 128. L2 qualifies with `roll_limit` 128, so its rolling part barely acts.
- 2026-12-28 (M4): Full-engine p95 is 0.30 ms (FP32) and 0.33 ms (INT8), one thread, on AC (`results/edge_bench.json`). `served_model` is fp32: equal dev recall, lower p95.
- 2026-12-28 (M4): Choices the design left open: false alarms and range scores are pooled over channels; L1 margins are chosen at debounce 1; exact ties in tuning go to the higher limits; the z search steps by 0.5.
- 2026-12-28 (M5): The fault campaign has run once (`results/test_runs.jsonl`, kind campaign). Source for the numbers below: `results/fault_campaign.json`, 57 channels, served hybrid FP32 vs static.
- 2026-12-28 (M5): Hybrid beats static clearly on frozen (0.817 vs 0.010), replay (0.646 / 0.340 / 0.257 vs 0.035 / 0.027 / 0.018 at noise 0 / 0.05 / 0.2) and stealthy bias (0.035 / 0.304 / 0.684 vs 0 by construction).
- 2026-12-28 (M5): Drift and noise burst detection rates are level (intervals of the difference include 0). Static is faster on noise bursts (median 8 / 1 / 0 frames vs 10 / 5 / 4); it has no debounce and the hybrid waits 5 frames.
- 2026-12-28 (M5): Hybrid false alarms on clean copies are 0.560 per 1,000 frames vs 0.078 for static (duty 0.027 vs 0.017).
- 2026-12-28 (M5): Weak spots: stealth bias at 0.5 x scale (0.035), 2 x scale drift on non-flat channels (0.450, static the same), replay on the 22 of 57 channels where the replay guard abstains (0.150 to 0.191).
- 2026-12-28 (M5): Some no-op injections are still detected (seen on dev): an exact hold on a channel that normally jitters trips the flatline guard. They stay excluded, as design §6 says.
- 2026-12-28 (M5): Choices the design left open: drift and bias direction is random per seed; a capped site keeps its first 3,000 frames; false alarms are per system, not per cell; the session producer computes a frame only when the stream asks (no queue); a never-read session holds its slot for 60 s.
- 2026-12-28 (M5): `SessionManager` defines `__len__`, so never write `manager or SessionManager()`. It passed the in-process tests; only the live-server tests caught it.
- 2026-12-28 (M6): The console loads every metric, interval, run count and hash from `/api/results/*`. Fault modes, severities and UI settings (speeds, demo channel A-4, 300-frame lead-in) are constants in `web/`.
- 2026-12-28 (M6): `useSession` must send the DELETE before closing the `EventSource`; closing first frees the slot and the DELETE then logs a 404 in the browser. `POST /api/sessions` now closes a session whose client left while it was being built.
- 2026-12-28 (M6): Live time-to-detect has no clean copy to pair with: it counts to the first alarm that switches on inside the fault window. It is not the campaign's scoring, and the lab says so.
- 2026-12-28 (M6): On A-4 from frame 0, live injections were detected for drift 5, frozen, noise burst 3; replay 0.05 and stealth bias 1 were missed by both systems. One run on one channel, not a result.
- 2026-12-28 (M6): Choices the design left open: the console says "81 labeled channels (P-2 has two label rows)" so that no count is typed into the UI; the offline banner replaces the view rather than leaving stale numbers on screen; `next.config.ts` has no `cacheComponents`; `@types/node` is 24, which vitest 5 needs.
- 2026-12-28 (M7): Published at https://github.com/guptaparin/nasa-telemetry-engine (public). README tables are generated; `tests/test_readme.py` fails on drift.
- 2026-12-28 (M7): Session requests abort after 10 s (`web/lib/api.ts`). The queue is shared per tab, so an unanswered request used to block it.
- 2026-12-28 (M7): `start.sh` was only parsed with `bash -n` and its port check run once in Git Bash. Automatic browser opening was not exercised in either launcher.
- 2026-12-28 (M7): GitHub renders a README about 570 px wide in a narrow window and hides extra table columns. The results table is split so that false alarms stay visible.
- 2026-12-28 (M7): README media was captured from the running console with headless Edge; the GIF was assembled with the `sharp` in `web/node_modules`. The capture script is not in the repo.
