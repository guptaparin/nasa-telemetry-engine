import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { AlertLog } from "@/components/AlertLog";

describe("AlertLog", () => {
  it("names the layer, reason and score of each alert", () => {
    render(
      <AlertLog
        alerts={[
          { seq: 2143, system: "hybrid", reasons: ["forecast"], scores: { l1: 0.2, l3: 1.42 }, fused: 1.42 },
          { seq: 2097, system: "hybrid", reasons: ["slew"], scores: { l1: 1.1 }, fused: 1.1 },
          { seq: 2001, system: "static", reasons: ["static"], scores: { static: 1.2 }, fused: 1.2 },
        ]}
      />,
    );
    const rows = screen.getAllByRole("listitem").map((li) => li.textContent);
    expect(rows[0]).toMatch(/002143.*L3.*FORECAST.*1\.42/);
    expect(rows[1]).toMatch(/002097.*L1.*SLEW.*1\.10/);
    expect(rows[2]).toMatch(/002001.*STATIC.*1\.20/);
  });

  it("says when nothing has alarmed", () => {
    render(<AlertLog alerts={[]} />);
    expect(screen.getByText("No alerts in this session.")).toBeTruthy();
  });
});
