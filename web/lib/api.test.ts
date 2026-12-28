import { describe, expect, it, vi } from "vitest";

import {
  ApiError,
  API_URL,
  createSession,
  deleteSession,
  getResult,
  injectFault,
  SESSION_TIMEOUT_MS,
} from "@/lib/api";
import { fakeApi, json } from "@/test/fakes";

describe("api", () => {
  it("defaults to the local API", () => {
    expect(API_URL).toBe("http://127.0.0.1:8000");
  });

  it("passes the server's 503 message on", async () => {
    fakeApi(() => json({ detail: "results/x.json is missing. Run: python -m x" }, 503));
    const error = await getResult("test_eval").catch((e) => e as ApiError);
    expect(error).toMatchObject({ status: 503, message: expect.stringContaining("python -m x") });
  });

  it("reports an unreachable server as offline", async () => {
    vi.stubGlobal("fetch", async () => Promise.reject(new TypeError("Failed to fetch")));
    const error = await getResult("test_eval").catch((e) => e as ApiError);
    expect(error).toMatchObject({ status: null });
  });

  it("deletes a session with keepalive and ignores one that is already gone", async () => {
    const api = fakeApi(() => json({ detail: "unknown session" }, 404));
    await deleteSession("abc");
    expect(api.calls[0]).toMatchObject({ method: "DELETE", url: `${API_URL}/api/sessions/abc` });
    expect(api.calls[0].init.keepalive).toBe(true);
  });

  it.each([
    ["create", () => createSession("P-1", 0, 50)],
    ["inject", () => injectFault("abc", "drift", 2)],
    ["delete", () => deleteSession("abc")],
  ])("gives up on an unanswered %s request", async (_, request) => {
    vi.useFakeTimers();
    fakeApi(() => new Promise<Response>(() => {}));
    let settled: unknown = "pending";
    void request().then(
      () => (settled = "resolved"),
      (error: ApiError) => (settled = error.status),
    );
    await vi.advanceTimersByTimeAsync(SESSION_TIMEOUT_MS);
    // a failed delete is swallowed; the others report the server as unreachable
    expect([null, "resolved"]).toContain(settled);
    vi.useRealTimers();
  });
});
