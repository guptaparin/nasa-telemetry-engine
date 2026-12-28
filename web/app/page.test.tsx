import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import FlightDeck from "@/app/page";
import { channel, fakeApi, FakeEventSource, frame, json } from "@/test/fakes";

const channels = [channel("A-4"), channel("P-1", { split: "dev", events: [] })];
const api = () =>
  fakeApi((c) => (c.url.endsWith("/api/channels") ? json({ channels }) : undefined));

describe("Flight Deck", () => {
  it("autoplays the held-out demo channel shortly before its event, and says why", async () => {
    const { posts, calls } = api();
    render(<FlightDeck />);
    await waitFor(() => expect(posts()).toHaveLength(1));
    const body = JSON.parse(posts()[0].init.body as string);
    expect(body).toEqual({ channel: "A-4", start: 4250, speed: 50 });
    expect(screen.getByText(/picked for clarity/)).toBeTruthy();
    expect(calls.length).toBeGreaterThan(0);
  });

  it("shows WARM-UP until the forecaster speaks, and restarts on a new channel", async () => {
    const { posts, deleted } = api();
    render(<FlightDeck />);
    await waitFor(() => expect(FakeEventSource.all).toHaveLength(1));
    act(() => FakeEventSource.all[0].emit("frame", frame(4250, { prediction: null })));
    await waitFor(() => expect(screen.getAllByText("WARM-UP").length).toBeGreaterThan(0));

    fireEvent.change(screen.getByLabelText("Channel"), { target: { value: "P-1" } });
    await waitFor(() => expect(posts()).toHaveLength(2));
    expect(deleted()).toEqual(["s1"]);
    expect(JSON.parse(posts()[1].init.body as string)).toMatchObject({ channel: "P-1", start: 0 });
  });
});
