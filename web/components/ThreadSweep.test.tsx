import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ThreadSweep } from "@/components/ThreadSweep";
import { edgeBench } from "@/test/fixtures";

describe("ThreadSweep", () => {
  it("plots and tabulates p95 for every thread count", () => {
    const { container } = render(<ThreadSweep data={edgeBench()} />);
    const label = screen.getByRole("img", { name: /Engine.*SMAP/ }).getAttribute("aria-label")!;
    expect(label).toContain("1 thread: FP32 0.257 ms, INT8 0.357 ms");
    expect(label).toContain("4 threads: FP32 0.307 ms, INT8 0.407 ms");
    expect(container.querySelectorAll("circle").length).toBe(8);
  });
});
