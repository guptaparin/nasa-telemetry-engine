import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { TopBar } from "@/components/TopBar";

vi.mock("next/navigation", () => ({ usePathname: () => "/lab" }));

describe("TopBar", () => {
  it("links the three views and marks the current one", () => {
    render(<TopBar />);
    expect(screen.getAllByRole("link").map((a) => a.getAttribute("href"))).toEqual(["/", "/lab", "/bench"]);
    expect(screen.getByRole("link", { name: "Fault Lab" }).getAttribute("aria-current")).toBe("page");
  });
});
