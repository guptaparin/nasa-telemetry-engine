import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { LayerPanel } from "@/components/LayerPanel";
import { frame } from "@/test/fakes";

const row = (name: RegExp) => within(screen.getByText(name).closest("li")!);

describe("LayerPanel", () => {
  it("shows WARM-UP, not a score, while the forecaster has no prediction", () => {
    render(<LayerPanel latest={frame(5, { prediction: null, scores: { l1: 0.25, l2: 0.5, l3: 0 } })} />);
    expect(row(/L3 FORECAST/).getByText("WARM-UP")).toBeTruthy();
    expect(row(/L3 FORECAST/).queryByText("0.00")).toBeNull();
    expect(row(/L1 GUARDS/).getByText("0.25")).toBeTruthy();
  });

  it("says ALARM in words as well as color", () => {
    render(<LayerPanel latest={frame(200, { scores: { l1: 0.3, l2: 0.5, l3: 1.42 }, alarm: true })} />);
    const l3 = row(/L3 FORECAST/);
    expect(l3.getByText("ALARM").className).toContain("alarm");
    expect(l3.getByText("1.42")).toBeTruthy();
    expect(row(/L1 GUARDS/).getByText("NOMINAL")).toBeTruthy();
    expect(row(/HYBRID/).getByText("ALARM")).toBeTruthy();
    expect(row(/STATIC LIMITS/).getByText("NOMINAL")).toBeTruthy();
  });

  it("claims nothing before the first frame", () => {
    render(<LayerPanel latest={undefined} />);
    expect(screen.queryByText("NOMINAL")).toBeNull();
    expect(screen.getAllByText("NO DATA")).toHaveLength(5);
  });
});
