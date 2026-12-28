import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { CompareLanes } from "@/components/CompareLanes";
import type { FaultRun } from "@/lib/frames";
import { frame } from "@/test/fakes";

const run = (over: Partial<FaultRun>): FaultRun => ({
  mode: "drift",
  severity: 2,
  onset: 100,
  last: 299,
  done: true,
  hybrid: { detected: null, already: false },
  static: { detected: null, already: false },
  ...over,
});
const lane = (name: string) => within(screen.getByRole("group", { name }));

describe("CompareLanes", () => {
  it("draws both lanes on one time axis", () => {
    const frames = [frame(150, { alarm: true, static_alarm: true }), frame(151)];
    const { container } = render(<CompareLanes frames={frames} domain={[100, 699]} fault={run({})} />);
    const ticks = [...container.querySelectorAll("rect.on")].map((r) => r.getAttribute("x"));
    expect(ticks).toHaveLength(2);
    expect(ticks[0]).toBe(ticks[1]);
  });

  it("reads NOT DETECTED for a finished fault that raised no alarm", () => {
    render(<CompareLanes frames={[]} domain={[0, 599]} fault={run({ hybrid: { detected: 12, already: false } })} />);
    expect(lane("Hybrid").getByText("DETECTED after 12 frames")).toBeTruthy();
    expect(lane("Static-Only").getByText("NOT DETECTED")).toBeTruthy();
  });

  it("waits while the fault is still running", () => {
    render(<CompareLanes frames={[]} domain={[0, 599]} fault={run({ done: false })} />);
    expect(screen.getAllByText("Watching")).toHaveLength(2);
  });

  it("credits nothing to an alarm that was already on", () => {
    render(<CompareLanes frames={[]} domain={[0, 599]} fault={run({ static: { detected: null, already: true } })} />);
    expect(lane("Static-Only").getByText("Already alarming at onset, no new alarm")).toBeTruthy();
  });

  it("says when nothing has been injected", () => {
    render(<CompareLanes frames={[]} domain={[0, 599]} fault={null} />);
    expect(screen.getAllByText("No fault injected")).toHaveLength(2);
  });
});
