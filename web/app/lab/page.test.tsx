import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import Lab from "@/app/lab/page";
import { channel, fakeApi, FakeEventSource, frame, json } from "@/test/fakes";

const channels = [channel("A-4")];

describe("Fault Lab", () => {
  it("streams from the beginning, injects, and times each system", async () => {
    const api = fakeApi((c) => (c.url.endsWith("/api/channels") ? json({ channels }) : undefined));
    render(<Lab />);
    await waitFor(() => expect(FakeEventSource.all).toHaveLength(1));
    expect(JSON.parse(api.posts()[0].init.body as string)).toMatchObject({ channel: "A-4", start: 0 });

    const source = FakeEventSource.all[0];
    act(() => {
      source.emit("status", { session_id: "s1", replay_after: 400, start: 0 });
      source.emit("frame", frame(0));
    });
    const drift = await screen.findByRole("button", { name: "Gradual drift" });
    await waitFor(() => expect((drift as HTMLButtonElement).disabled).toBe(false));
    await act(async () => fireEvent.click(drift));
    const post = api.calls.find((c) => c.url.endsWith("/api/sessions/s1/inject"))!;
    expect(JSON.parse(post.init.body as string)).toEqual({ mode: "drift", severity: 5 });

    act(() => {
      source.emit("frame", frame(1, { fault: { mode: "drift", severity: 5, frame: 0 } }));
      source.emit("frame", frame(2, { fault: { mode: "drift", severity: 5, frame: 1 }, alarm: true }));
      source.emit("frame", frame(3));
    });
    await screen.findByText("DETECTED after 1 frames");
    expect(screen.getByText("NOT DETECTED")).toBeTruthy();
  });
});
