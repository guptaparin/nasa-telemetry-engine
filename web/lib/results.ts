// Shapes of the saved result files, as far as the Benchmark Lab reads them.
export type Interval = [number, number];

export type Metrics = {
  events: number;
  event_recall: number;
  event_precision: number;
  event_f1: number;
  range_f1: number;
  pr_auc: number;
  prevalence: number;
  delay_median: number | null;
  delay_p90: number | null;
  fa_per_1000: number;
  duty: number;
  ci95: Partial<Record<string, Interval>>;
};

export type ClassScore = {
  events: number;
  detected: number;
  recall: number;
  recall_ci95: Interval;
  delay_median: number | null;
  delay_p90: number | null;
};

export type Variant = {
  all: Metrics;
  breakdown: Record<"SMAP" | "MSL" | "flat" | "non_flat", Metrics>;
  by_class: Record<"point" | "contextual", ClassScore>;
  budget_held: { fa_per_1000: boolean; duty: boolean };
  always_on_channels: string[];
  events_in_always_on_channels: number;
};

export type Run = {
  kind: "eval" | "campaign";
  run: number;
  commit: string;
  config_sha256: string;
  time: string;
  reason: string | null;
};

export type TestEval = {
  test_runs: Run[];
  served_model: string;
  config_sha256: string;
  budget: { fa_per_1000: number; duty: number };
  intervals: { method: string; resamples: number; seed: number };
  channels: string[];
  variants: Record<string, Variant>;
  versus_last_value: Record<string, Record<string, { difference: number; ci95: Interval }>>;
  footnote_legacy_pa_f1: { note: string; values: Record<string, number> };
};

export type CellScore = {
  detected: number;
  rate: number;
  rate_ci95: Interval;
  delay_median: number | null;
  delay_p90: number | null;
  flat: { scored: number; rate: number };
  non_flat: { scored: number; rate: number };
};

export type Campaign = {
  test_runs: Run[];
  channels: string[];
  replay_guard: { eligible: number; channels: number };
  false_alarms: Record<
    "hybrid" | "static",
    { fa_per_1000: number; fa_per_1000_ci95: Interval; duty: number }
  >;
  cells: {
    mode: string;
    severity: number;
    trials: number;
    noop: number;
    scored: number;
    hybrid: CellScore;
    static: CellScore;
    hybrid_minus_static: { difference: number; ci95: Interval };
  }[];
};

export type Timing = {
  median: { p50_ms: number; p95_ms: number; p99_ms: number };
  range: { p95_ms: Interval };
  rss_mb: number;
};

type Machine = {
  cpu: string;
  os: string;
  power: { on_ac: boolean; mode: string };
  repeats: number;
};

type Precisions<T> = Record<string, Record<"fp32" | "int8", T & { threads: Record<string, Timing> }>>;

export type EdgeBench = {
  model: Machine & {
    models: Precisions<{ file_kb: number }>;
    export: Record<
      string,
      {
        fp32_val_huber: number;
        int8_val_huber: number;
        int8_vs_fp32_abs: { mean: number; p99: number; max: number };
      }
    >;
  };
  engine: Machine & {
    budget_p95_ms: number;
    within_budget: boolean;
    models: Precisions<{ state_bytes: number }>;
  };
};

export type ProvenanceFile = {
  test_run: Run;
  files_sha256: Record<string, string>;
  versions: Record<string, string>;
  cpu: string;
  os: string;
};

export const VARIANT_NAMES: Record<string, string> = {
  static: "Static limits",
  l1: "L1 guards only",
  l2: "L2 statistical only",
  last_value: "Last value + threshold",
  l3_fp32: "L3 TCN FP32",
  l3_int8: "L3 TCN INT8",
  hybrid_fp32: "Hybrid FP32",
  hybrid_int8: "Hybrid INT8",
};
export const nameOf = (variant: string) => VARIANT_NAMES[variant] ?? variant;

export const modeName = (mode: string) =>
  ({
    drift: "Gradual drift",
    frozen: "Frozen sensor",
    replay: "Replay",
    stealth_bias: "Stealthy bias",
    noise_burst: "Noise burst",
  })[mode] ?? mode;
