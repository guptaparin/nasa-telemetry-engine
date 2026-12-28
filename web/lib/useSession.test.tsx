import { act, renderHook, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import { describe, expect, it, vi } from "vitest";

import { SESSION_TIMEOUT_MS } from "@/lib/api";
import { useSession } from "@/lib/useSession";
import { fakeApi, FakeEventSource, frame, json } from "@/test/fakes";

const source = () => FakeEventSource.all.at(-1)!;

async function started(api = fakeApi()) {
  const hook = renderHook(() => useSession());
  await act(async () => hook.result.current.start("P-1", 0, 50));
  await waitFor(() => expect(FakeEventSource.all.length).toBeGreaterThan(0));
  return { api, ...hook };
}

describe("useSession", () => {
  it("streams frames and alerts", async () => {
    const { result } = await started();
    act(() => {
      source().emit("status", { session_id: "s1", warmup: 128 });
      source().emit("frame", frame(0));
      source().emit("frame", frame(1));
      source().emit("alert", { seq: 1, system: "hybrid", reasons: ["slew"] });
    });
    await waitFor(() => expect(result.current.frames).toHaveLength(2));
    expect(result.current.status).toBe("streaming");
    expect(result.current.received).toBe(2);
    expect(result.current.alerts).toHaveLength(1);
  });

  it("closes the stream and deletes the session on unmount", async () => {
    const { api, unmount } = await started();
    unmount();
    await waitFor(() => expect(source().closed).toBe(true));
    expect(api.deleted()).toEqual(["s1"]);
    expect(api.calls.at(-1)!.init.keepalive).toBe(true);
  });

  it("releases the old session before asking for a new one", async () => {
    const { api, result } = await started();
    await act(async () => result.current.start("P-2", 0, 50));
    await waitFor(() => expect(api.posts()).toHaveLength(2));
    await waitFor(() => expect(FakeEventSource.all[0].closed).toBe(true));
    expect(api.calls.map((c) => c.method)).toEqual(["POST", "DELETE", "POST"]);
  });

  it("sends the DELETE while the stream is still open", async () => {
    // closing first frees the slot on the server, and the DELETE then answers 404
    let openAtDelete: boolean | undefined;
    const { unmount } = await started(
      fakeApi((c) => {
        if (c.method === "DELETE") openAtDelete = !source().closed;
        return undefined;
      }),
    );
    unmount();
    await waitFor(() => expect(source().closed).toBe(true));
    expect(openAtDelete).toBe(true);
  });

  it("releases on pagehide", async () => {
    const { api } = await started();
    await act(async () => void window.dispatchEvent(new Event("pagehide")));
    await waitFor(() => expect(source().closed).toBe(true));
    expect(api.deleted()).toEqual(["s1"]);
  });

  it("releases when the stream fails, and does not let EventSource retry", async () => {
    const { api, result } = await started();
    await act(async () => source().onerror!());
    await waitFor(() => expect(source().closed).toBe(true));
    expect(api.deleted()).toEqual(["s1"]);
    expect(result.current.status).toBe("disconnected");
    expect(result.current.frames).toEqual([]);
  });

  it("deletes a session that is created after it was abandoned", async () => {
    let answer!: (r: Response) => void;
    const api = fakeApi((call) =>
      call.method === "POST" ? new Promise<Response>((r) => (answer = r)) : undefined,
    );
    const hook = renderHook(() => useSession());
    await act(async () => hook.result.current.start("P-1", 0, 50));
    await waitFor(() => expect(api.posts()).toHaveLength(1));
    hook.unmount();
    await act(async () => answer(json({ session_id: "late" })));
    await waitFor(() => expect(api.deleted()).toEqual(["late"]));
    expect(FakeEventSource.all).toHaveLength(0);
  });

  it("opens one session under StrictMode's double mount", async () => {
    const api = fakeApi();
    const hook = renderHook(() => useSession({ channel: "P-1", start: 0, speed: 50 }), {
      wrapper: StrictMode,
    });
    await waitFor(() => expect(FakeEventSource.all).toHaveLength(1));
    expect(api.posts()).toHaveLength(1);
    hook.unmount();
  });

  it("shows the server's words when a session is refused", async () => {
    fakeApi((c) => (c.method === "POST" ? json({ detail: "at most 4 sessions" }, 429) : undefined));
    const hook = renderHook(() => useSession());
    await act(async () => hook.result.current.start("P-1", 0, 50));
    await waitFor(() => expect(hook.result.current.status).toBe("error"));
    expect(hook.result.current.error).toBe("at most 4 sessions");
  });

  it("closes when the stream ends, and leaves the slot the server already freed", async () => {
    const { api, result } = await started();
    await act(async () => source().emit("end", { seq: 9, reason: "end_of_stream" }));
    expect(result.current.status).toBe("ended");
    expect(source().closed).toBe(true);
    expect(api.deleted()).toEqual([]);
  });

  it.each(["POST", "DELETE"])("is not blocked for good by an unanswered %s", async (method) => {
    vi.useFakeTimers();
    let hung = false;
    const api = fakeApi((c) => {
      if (c.method !== method || hung) return undefined;
      hung = true;
      return new Promise<Response>(() => {});
    });
    const hook = renderHook(() => useSession());
    await act(async () => hook.result.current.start("P-1", 0, 50));
    await act(async () => hook.result.current.start("P-2", 0, 50));
    await act(async () => void (await vi.advanceTimersByTimeAsync(SESSION_TIMEOUT_MS)));
    expect(api.posts()).toHaveLength(2);
    expect(FakeEventSource.all.at(-1)?.closed).toBe(false);
    hook.unmount();
    vi.useRealTimers();
  });
});
