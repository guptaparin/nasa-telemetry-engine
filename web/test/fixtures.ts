// Made-up result files with odd values, so a test can tell they came from here. Unit tests only.
import type { Campaign, EdgeBench, Metrics, ProvenanceFile, TestEval, Variant } from "@/lib/results";

export const metrics = (recall = 0.111): Metrics => ({
  events: 7,
  event_recall: recall,
  event_precision: 0.222,
  event_f1: 0.333,
  range_f1: 0.444,
  pr_auc: 0.555,
  prevalence: 0.066,
  delay_median: 17,
  delay_p90: 93,
  fa_per_1000: 0.777,
  duty: 0.088,
  ci95: {
    event_recall: [0.101, 0.121],
    event_precision: [0.201, 0.241],
    event_f1: [0.301, 0.361],
    range_f1: [0.401, 0.481],
    pr_auc: [0.501, 0.601],
    delay_median: [11, 23],
    fa_per_1000: [0.701, 0.801],
    duty: [0.081, 0.091],
  },
});

const variant = (recall: number): Variant => ({
  all: metrics(recall),
  breakdown: {
    SMAP: metrics(0.612),
    MSL: metrics(0.613),
    flat: metrics(0.614),
    non_flat: metrics(0.615),
  },
  by_class: {
    point: { events: 4, detected: 3, recall: 0.75, recall_ci95: [0.7, 0.8], delay_median: 5, delay_p90: 9 },
    contextual: { events: 3, detected: 0, recall: 0, recall_ci95: [0, 0], delay_median: null, delay_p90: null },
  },
  budget_held: { fa_per_1000: true, duty: false },
  always_on_channels: ["Z-9"],
  events_in_always_on_channels: 2,
});

const run = (n: number, kind: "eval" | "campaign", reason: string | null) => ({
  kind,
  run: n,
  commit: `${kind}commit${n}`,
  config_sha256: "c0ffee",
  time: `2001-02-0${n}T00:00:00+00:00`,
  reason,
});

export const testEval = (recall = 0.111): TestEval => ({
  test_runs: [run(1, "eval", null), run(2, "eval", "a stated reason")],
  served_model: "fp32",
  config_sha256: "c0ffee",
  budget: { fa_per_1000: 1.5, duty: 0.09 },
  intervals: { method: "bootstrap over channels", resamples: 123, seed: 1 },
  channels: ["A-1", "A-2", "A-3"],
  variants: { static: variant(0.911), l3_fp32: variant(0.912), hybrid_fp32: variant(recall) },
  versus_last_value: {
    l3_fp32: { event_recall: { difference: 0.123, ci95: [0.023, 0.223] } },
  },
  footnote_legacy_pa_f1: {
    note: "Point-adjusted F1: legacy, inflated; do not compare.",
    values: { static: 0.98765, hybrid_fp32: 0.97654 },
  },
});

const system = (rate: number) => ({
  detected: 1,
  rate,
  rate_ci95: [rate - 0.01, rate + 0.01] as [number, number],
  delay_median: 42,
  delay_p90: 84,
  flat: { scored: 2, rate: 0.5 },
  non_flat: { scored: 3, rate: 0.25 },
});

export const campaign = (): Campaign => ({
  test_runs: [run(1, "campaign", null)],
  channels: ["A-1", "A-2"],
  replay_guard: { eligible: 1, channels: 2 },
  false_alarms: {
    hybrid: { fa_per_1000: 0.321, fa_per_1000_ci95: [0.3, 0.4], duty: 0.012 },
    static: { fa_per_1000: 0.045, fa_per_1000_ci95: [0.01, 0.09], duty: 0.006 },
  },
  cells: [
    {
      mode: "stealth_bias",
      severity: 2,
      trials: 9,
      noop: 4,
      scored: 5,
      hybrid: system(0.654),
      static: { ...system(0), delay_median: null, delay_p90: null },
      hybrid_minus_static: { difference: 0.654, ci95: [0.5, 0.7] },
    },
  ],
});

const timing = (p95: number) => ({
  median: { p50_ms: p95 / 2, p95_ms: p95, p99_ms: p95 * 2 },
  range: { p95_ms: [p95 - 0.01, p95 + 0.01] as [number, number] },
  rss_mb: 96.4,
});

export const edgeBench = (): EdgeBench => {
  const machine = { cpu: "Test CPU", os: "TestOS", power: { on_ac: true, mode: "test mode" }, repeats: 3 };
  const threads = (p95: number) => ({ "1": timing(p95), "4": timing(p95 + 0.05) });
  return {
    model: {
      ...machine,
      models: { smap: { fp32: { file_kb: 169.4, threads: threads(0.201) }, int8: { file_kb: 78.4, threads: threads(0.301) } } },
      export: {
        smap: {
          fp32_val_huber: 0.0711,
          int8_val_huber: 0.0822,
          int8_vs_fp32_abs: { mean: 0.0333, p99: 0.1444, max: 2.5556 },
        },
      },
    },
    engine: {
      ...machine,
      budget_p95_ms: 5,
      within_budget: true,
      models: { smap: { fp32: { state_bytes: 95100, threads: threads(0.257) }, int8: { state_bytes: 111484, threads: threads(0.357) } } },
    },
  };
};

export const provenance = (): ProvenanceFile => ({
  test_run: run(1, "eval", null),
  files_sha256: { "artifacts/fake.onnx": "deadbeef" },
  versions: { python: "9.9.9" },
  cpu: "Test CPU",
  os: "TestOS",
});
