import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Readouts } from "@/components/Readouts";
import { frame } from "@/test/fakes";

describe("Readouts", () => {
  it("shows the frame's sequence, value, prediction and measured step time", () => {
    const { container } = render(<Readouts latest={frame(2143, { value: 0.4127, prediction: 0.4011, step_ms: 0.2468 })} />);
    for (const text of ["002143", "+0.4127", "+0.4011", "0.247 ms"]) expect(container.textContent).toContain(text);
  });

  it("shows WARM-UP instead of a prediction", () => {
    const { container } = render(<Readouts latest={frame(3, { prediction: null })} />);
    expect(container.textContent).toContain("WARM-UP");
  });

  it("shows dashes, not zeros, before any frame", () => {
    const { container } = render(<Readouts latest={undefined} />);
    expect(container.textContent).not.toMatch(/\d/);
  });
});
