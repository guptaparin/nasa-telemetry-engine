import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { AblationTable } from "@/components/AblationTable";
import { testEval } from "@/test/fixtures";

const hybrid = () => within(screen.getAllByRole("row", { name: /Hybrid FP32/ })[0]);

describe("AblationTable", () => {
  it("renders whatever the file says", () => {
    const { rerender } = render(<AblationTable data={testEval(0.111)} />);
    expect(hybrid().getByText("0.111")).toBeTruthy();
    rerender(<AblationTable data={testEval(0.987)} />);
    expect(hybrid().getByText("0.987")).toBeTruthy();
    expect(hybrid().queryByText("0.111")).toBeNull();
  });

  it("shows intervals, the budget, and the breakdowns", () => {
    const { container } = render(<AblationTable data={testEval()} />);
    expect(hybrid().getByText("0.101 to 0.121")).toBeTruthy();
    for (const text of ["1.5", "0.090", "0.612", "0.613", "0.614", "0.615", "Z-9", "+0.123"]) {
      expect(container.textContent).toContain(text);
    }
    const budget = within(screen.getAllByRole("row", { name: /Hybrid FP32/ })[1]);
    expect(budget.getByText("over: duty")).toBeTruthy();
  });

  it("keeps the budget check out of the wide metric table", () => {
    render(<AblationTable data={testEval()} />);
    expect(hybrid().queryByText("over: duty")).toBeNull();
  });

  it("keeps point-adjusted F1 to the footnote", () => {
    const { container } = render(<AblationTable data={testEval()} />);
    const footnote = container.querySelector(".footnote")!;
    expect(footnote.textContent).toContain("do not compare");
    expect(footnote.textContent).toContain("0.988");
    const outside = container.cloneNode(true) as HTMLElement;
    outside.querySelector(".footnote")!.remove();
    expect(outside.textContent).not.toMatch(/0\.988|0\.977|PA-F1|Point-adjusted/);
  });
});
