# NASA Telemetry Anomaly Engine

Streaming anomaly and spoofing detection on real NASA SMAP/MSL telemetry: Python engine (ONNX Runtime), FastAPI with SSE, Next.js 16 console. Portfolio project by Parin Gupta.

- Design and definitions: `docs/design.md`
- Tasks and checkpoints: `docs/plan.md`

If code and design disagree, stop and ask. Do not quietly change either.

## Status

| Milestone | State |
|---|---|
| 1. Data foundation | not started |
| 2. Streaming core, L1, L2 | not started |
| 3. Forecaster and ONNX | not started |
| 4. Threshold, tuning, test evaluation | not started |
| 5. Fault suite and API | not started |
| 6. Mission Control Console | not started |
| 7. Release | not started |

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

These are the planned commands. Confirm each one when its milestone creates it.

```powershell
.venv\Scripts\python -m telemetry_engine.data.download
.venv\Scripts\python -m pytest -n 4
.venv\Scripts\python -m ruff check .
npm --prefix web test
.\start.ps1
```

## Learned so far

Nothing yet. Add short, dated entries at each checkpoint.
