import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { StripChart } from "@/components/StripChart";
import { frame } from "@/test/fakes";

const series = ["value", "prediction"] as const;
const chart = (frames: ReturnType<typeof frame>[]) =>
  render(
    <StripChart frames={frames} domain={[0, 9]} series={[...series]} band commands events={[]} height={200} />,
  );

describe("StripChart", () => {
  it("breaks the predicted line where there is no prediction", () => {
    const frames = [0, 1, 2, 3, 4].map((i) => frame(i, i === 2 ? { prediction: null } : {}));
    const { container } = chart(frames);
    const d = container.querySelector("path.prediction")!.getAttribute("d")!;
    expect(d.match(/M/g)).toHaveLength(2);
    expect(d).not.toContain("NaN");
  });

  it("draws no prediction line during warm-up", () => {
    const { container } = chart([frame(0, { prediction: null, band_low: null, band_high: null })]);
    expect(container.querySelector("path.prediction")!.getAttribute("d")).toBe("");
  });

  it("states the latest values in its label", () => {
    chart([frame(6), frame(7, { value: 0.4127, prediction: 0.4011 })]);
    const label = screen.getByRole("img").getAttribute("aria-label");
    expect(label).toContain("Sequence 7");
    expect(label).toContain("0.4127");
    expect(label).toContain("0.4011");
  });

  it("says so when there is no data", () => {
    chart([]);
    expect(screen.getByRole("img").getAttribute("aria-label")).toContain("No frames");
  });

  it("reads out a frame with the arrow keys", () => {
    chart([frame(0, { value: 0.125 }), frame(1, { value: 0.875 })]);
    fireEvent.keyDown(screen.getByRole("group"), { key: "ArrowLeft" });
    expect(screen.getByRole("tooltip").textContent).toContain("0.8750");
    fireEvent.keyDown(screen.getByRole("group"), { key: "ArrowLeft" });
    expect(screen.getByRole("tooltip").textContent).toContain("0.1250");
  });
});
