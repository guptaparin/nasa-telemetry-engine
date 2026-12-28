import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { FaultMatrix } from "@/components/FaultMatrix";
import { campaign } from "@/test/fixtures";

describe("FaultMatrix", () => {
  it("shows both systems with intervals, delays, no-ops and false alarms", () => {
    const { container } = render(<FaultMatrix data={campaign()} />);
    const row = within(screen.getByRole("row", { name: /Stealthy bias/ }));
    expect(row.getByText("0.654")).toBeTruthy();
    expect(row.getByText("0.644 to 0.664")).toBeTruthy();
    expect(row.getByText("+0.654")).toBeTruthy();
    expect(row.getByText("4 of 9")).toBeTruthy();
    for (const text of ["0.321", "0.045", "1 of 2 channels"]) expect(container.textContent).toContain(text);
  });
});
