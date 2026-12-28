import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { EdgeTable } from "@/components/EdgeTable";
import { edgeBench } from "@/test/fixtures";

describe("EdgeTable", () => {
  it("compares FP32 and INT8 size, loss and latency", () => {
    const { container } = render(<EdgeTable data={edgeBench()} />);
    for (const text of ["169.4", "78.4", "0.0711", "0.0822", "2.556", "0.201", "0.301", "0.257", "95,100"]) {
      expect(container.textContent).toContain(text);
    }
    expect(container.textContent).toContain("within the 5 ms budget");
  });
});
