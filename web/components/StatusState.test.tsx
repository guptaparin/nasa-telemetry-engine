import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { StatusState } from "@/components/StatusState";
import { useResource } from "@/lib/useResource";
import { fakeApi, json } from "@/test/fakes";

function View() {
  const result = useResource<{ recall: number }>("/api/results/test_eval");
  if (result.state !== "ready") return <StatusState {...result} />;
  return <p>{result.data.recall}</p>;
}

describe("StatusState", () => {
  it("shows the server's command for a 503, and no numbers", async () => {
    const detail = "results/test_eval.json is missing. Run: python -m telemetry_engine.eval.run_test";
    fakeApi(() => json({ detail }, 503));
    const { container } = render(<View />);
    await screen.findByText(detail);
    expect(container.textContent).not.toMatch(/\d\.\d/);
  });

  it("says the API is offline and how to start it", () => {
    render(<StatusState state="error" status={null} detail="" />);
    expect(screen.getByRole("alert").textContent).toContain("python -m telemetry_engine.api.app");
  });

  it("announces loading", () => {
    render(<StatusState state="loading" />);
    expect(screen.getByRole("status").textContent).toContain("Loading");
  });
});
