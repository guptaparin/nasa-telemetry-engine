import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ChannelPicker } from "@/components/ChannelPicker";
import { channel } from "@/test/fakes";

describe("ChannelPicker", () => {
  const channels = [channel("A-4"), channel("P-1", { split: "dev", spacecraft: "MSL" })];

  it("marks each channel DEV or HELD-OUT", () => {
    render(<ChannelPicker channels={channels} selected="A-4" onSelect={() => {}} />);
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "A-4 SMAP HELD-OUT",
      "P-1 MSL DEV",
    ]);
  });

  it("reports the choice", () => {
    const chosen = vi.fn();
    render(<ChannelPicker channels={channels} selected="A-4" onSelect={chosen} />);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "P-1" } });
    expect(chosen).toHaveBeenCalledWith("P-1");
  });
});
