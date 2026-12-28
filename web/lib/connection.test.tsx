import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { Connected, ConnectionProvider } from "@/lib/connection";
import { fakeApi, json } from "@/test/fakes";

const view = () =>
  render(
    <ConnectionProvider interval={10}>
      <Connected>
        <p>the view</p>
      </Connected>
    </ConnectionProvider>,
  );

describe("connection", () => {
  it("replaces the view with the offline banner, and brings it back", async () => {
    let up = false;
    vi.stubGlobal("fetch", async () => {
      if (!up) throw new TypeError("Failed to fetch");
      return json({ status: "ok" });
    });
    view();
    expect((await screen.findByRole("alert")).textContent).toContain("telemetry_engine.api.app");
    expect(screen.queryByText("the view")).toBeNull();
    up = true;
    await screen.findByText("the view");
  });

  it("shows the health check's command when data or models are missing", async () => {
    fakeApi(() => json({ detail: "Run: python -m telemetry_engine.data.download" }, 503));
    view();
    await screen.findByText("Run: python -m telemetry_engine.data.download");
  });
});
