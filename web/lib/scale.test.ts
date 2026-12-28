import { describe, expect, it } from "vitest";

import { linear, linePath, paddedDomain, ticks } from "@/lib/scale";

describe("scale", () => {
  it("maps a domain onto a range", () => {
    expect(linear([0, 10], [100, 0])(2.5)).toBe(75);
  });

  it("gives a flat signal a non-zero domain around it", () => {
    const [lo, hi] = paddedDomain([0.3, 0.3, 0.3]);
    expect(hi - lo).toBeGreaterThan(0);
    expect((lo + hi) / 2).toBeCloseTo(0.3);
  });

  it("has a usable domain with nothing to show", () => {
    const [lo, hi] = paddedDomain([]);
    expect(hi).toBeGreaterThan(lo);
  });

  it("breaks the line at a gap instead of drawing zero", () => {
    expect(linePath([[0, 1], [1, 2], null, [3, 4], [4, 5]])).toBe("M0 1L1 2M3 4L4 5");
  });

  it("picks round tick values inside the domain", () => {
    expect(ticks([-0.13, 1.02], 4)).toEqual([0, 0.5, 1]);
  });
});
