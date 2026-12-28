import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import Bench from "@/app/bench/page";
import { fakeApi, json } from "@/test/fakes";
import { campaign, edgeBench, provenance, testEval } from "@/test/fixtures";

const files: Record<string, unknown> = {
  test_eval: testEval(),
  fault_campaign: campaign(),
  edge_bench: edgeBench(),
  provenance: provenance(),
};

describe("Bench", () => {
  it("loads all four result files", async () => {
    const api = fakeApi((c) => json(files[c.url.split("/").pop()!]));
    render(<Bench />);
    await screen.findByText("deadbeef");
    expect(api.calls.map((c) => c.url.split("/api/")[1]).sort()).toEqual(
      ["results/edge_bench", "results/fault_campaign", "results/provenance", "results/test_eval"],
    );
  });

  it("names the command for a missing file and still shows the others", async () => {
    const detail = "results/edge_bench.json is missing. Run: python -m telemetry_engine.bench.latency";
    fakeApi((c) =>
      c.url.endsWith("edge_bench") ? json({ detail }, 503) : json(files[c.url.split("/").pop()!]),
    );
    const { container } = render(<Bench />);
    await screen.findByText(detail);
    await screen.findByText("deadbeef");
    expect(container.textContent).not.toContain("169.4");
  });
});
