// Stand-ins for the two browser APIs that reach the backend. Unit tests only.
import { vi } from "vitest";

import type { ChannelInfo, FrameEvent } from "@/lib/api";

export class FakeEventSource {
  static all: FakeEventSource[] = [];
  closed = false;
  onerror: (() => void) | null = null;
  private listeners: Record<string, ((e: { data: string }) => void)[]> = {};

  constructor(public url: string) {
    FakeEventSource.all.push(this);
  }

  addEventListener(name: string, listener: (e: { data: string }) => void) {
    (this.listeners[name] ??= []).push(listener);
  }

  close() {
    this.closed = true;
  }

  emit(name: string, data: unknown) {
    this.listeners[name]?.forEach((l) => l({ data: JSON.stringify(data) }));
  }
}

export type Call = { method: string; url: string; init: RequestInit };

export const json = (body: unknown, status = 200) =>
  new Response(status === 204 ? null : JSON.stringify(body), { status });

/** Records every request; sessions are numbered s1, s2, ... */
export function fakeApi(route?: (call: Call) => Response | Promise<Response> | undefined) {
  const calls: Call[] = [];
  let sessions = 0;
  FakeEventSource.all = [];
  vi.stubGlobal("EventSource", FakeEventSource);
  vi.stubGlobal("fetch", async (url: string, init: RequestInit = {}) => {
    const call = { method: init.method ?? "GET", url: String(url), init };
    calls.push(call);
    // like the real fetch, a request whose signal aborts rejects
    const aborted = new Promise<never>((_, reject) => {
      init.signal?.addEventListener("abort", () => reject(new DOMException("", "AbortError")));
    });
    const routed = await Promise.race([route?.(call), aborted]);
    if (routed) return routed;
    if (call.method === "POST" && call.url.endsWith("/api/sessions")) {
      return json({ session_id: `s${++sessions}` });
    }
    return json(null, call.method === "DELETE" ? 204 : 200);
  });
  return {
    calls,
    deleted: () => calls.filter((c) => c.method === "DELETE").map((c) => c.url.split("/").pop()),
    posts: () => calls.filter((c) => c.method === "POST" && c.url.endsWith("/api/sessions")),
  };
}

export const frame = (seq: number, over: Partial<FrameEvent> = {}): FrameEvent => ({
  seq,
  value: 0.5,
  clean: 0.5,
  prediction: 0.4,
  band_low: 0.3,
  band_high: 0.6,
  commands: [],
  scores: { l1: 0.1, l2: 0.2, l3: 0.3 },
  reasons: [],
  alarm: false,
  static_alarm: false,
  label: false,
  fault: null,
  step_ms: 0.25,
  ...over,
});

export const channel = (id: string, over: Partial<ChannelInfo> = {}): ChannelInfo => ({
  id,
  spacecraft: "SMAP",
  split: "test",
  flat: false,
  length: 8000,
  events: [{ start: 4550, end: 4660, class: "contextual" }],
  ...over,
});
