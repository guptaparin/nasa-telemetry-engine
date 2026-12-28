// The HTTP API of design §8. Types mirror telemetry_engine/api; nothing here holds a result.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";
export const START_API = "python -m telemetry_engine.api.app";

export type ResultName = "test_eval" | "fault_campaign" | "edge_bench" | "provenance";
export type System = "hybrid" | "static";
export type Mode = "drift" | "frozen" | "replay" | "stealth_bias" | "noise_burst";

// The protocol of design §6 (faults/inject.py SEVERITIES). The API refuses any other value.
export const MODES: { mode: Mode; label: string; unit: string; severities: number[] }[] = [
  { mode: "drift", label: "Gradual drift", unit: "× scale", severities: [2, 5, 10] },
  { mode: "frozen", label: "Frozen sensor", unit: "", severities: [1] },
  { mode: "replay", label: "Replay", unit: "noise σ", severities: [0, 0.05, 0.2] },
  { mode: "stealth_bias", label: "Stealthy bias", unit: "× scale", severities: [0.5, 1, 2] },
  { mode: "noise_burst", label: "Noise burst", unit: "× scale", severities: [1, 3, 6] },
];

export type Scores = Partial<Record<"l1" | "l2" | "l3", number>>;

export type FaultState = { mode: Mode; severity: number; frame: number };

export type FrameEvent = {
  seq: number;
  value: number;
  clean: number;
  prediction: number | null;
  band_low: number | null;
  band_high: number | null;
  commands: number[];
  scores: Scores;
  reasons: string[];
  alarm: boolean;
  static_alarm: boolean;
  label: boolean;
  fault: FaultState | null;
  step_ms: number;
};

export type AlertEvent = {
  seq: number;
  system: System;
  reasons: string[];
  scores: Scores & { static?: number };
  fused: number;
};

export type StatusEvent = {
  session_id: string;
  channel: string;
  spacecraft: string;
  split: "dev" | "test";
  start: number;
  speed: number;
  length: number;
  warmup: number;
  replay_after: number;
};

export type ChannelInfo = {
  id: string;
  spacecraft: string;
  split: "dev" | "test";
  flat: boolean;
  length: number;
  events: { start: number; end: number; class: string }[];
};

/** status is null when the server could not be reached at all. */
export class ApiError extends Error {
  constructor(
    public status: number | null,
    message: string,
  ) {
    super(message);
  }
}

export async function apiFetch<T>(
  path: string,
  init?: RequestInit,
  timeoutMs?: number,
): Promise<T> {
  const abort = new AbortController();
  const timer = timeoutMs ? setTimeout(() => abort.abort(), timeoutMs) : undefined;
  const offline = () =>
    new ApiError(null, abort.signal.aborted ? "the API did not answer" : "the API is not reachable");
  try {
    const response = await fetch(`${API_URL}${path}`, { ...init, signal: abort.signal }).catch(
      () => {
        throw offline();
      },
    );
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      const detail = typeof body?.detail === "string" ? body.detail : response.statusText;
      throw new ApiError(response.status, detail);
    }
    if (response.status === 204) return undefined as T;
    return (await response.json().catch(() => {
      throw offline();
    })) as T;
  } finally {
    clearTimeout(timer);
  }
}

// Session requests run one after another per tab, so one that is never answered must give up.
export const SESSION_TIMEOUT_MS = 10_000;

const post = <T>(path: string, body: unknown) =>
  apiFetch<T>(
    path,
    {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    },
    SESSION_TIMEOUT_MS,
  );

export const getResult = <T>(name: ResultName) => apiFetch<T>(`/api/results/${name}`);

export const createSession = (channel: string, start: number, speed: number) =>
  post<{ session_id: string }>("/api/sessions", { channel, start, speed });

export const injectFault = (id: string, mode: Mode, severity: number) =>
  post<{ starts_at: number }>(`/api/sessions/${id}/inject`, { mode, severity });

export const sessionEventsUrl = (id: string) => `${API_URL}/api/sessions/${id}/events`;

/** keepalive lets the request outlive a closing tab. A session already gone is fine. */
export async function deleteSession(id: string): Promise<void> {
  const init = { method: "DELETE", keepalive: true };
  await apiFetch(`/api/sessions/${id}`, init, SESSION_TIMEOUT_MS).catch(() => {});
}
