import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { InjectPanel } from "@/components/InjectPanel";

const props = { streaming: true, busy: false, received: 100, replayAfter: 400, onInject: () => {} };
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;

describe("InjectPanel", () => {
  it("has one button per fault mode", () => {
    render(<InjectPanel {...props} />);
    for (const name of ["Gradual drift", "Frozen sensor", "Replay", "Stealthy bias", "Noise burst"]) {
      expect(button(name)).toBeTruthy();
    }
  });

  it("keeps replay disabled until the server's history requirement is met", () => {
    const { rerender } = render(<InjectPanel {...props} received={399} />);
    expect(button("Replay").disabled).toBe(true);
    expect(screen.getByText("needs 400 frames of history (399 so far)")).toBeTruthy();
    rerender(<InjectPanel {...props} received={400} />);
    expect(button("Replay").disabled).toBe(false);
  });

  it("disables everything while a fault runs or nothing streams", () => {
    const { rerender } = render(<InjectPanel {...props} busy />);
    expect(button("Gradual drift").disabled).toBe(true);
    rerender(<InjectPanel {...props} streaming={false} />);
    expect(button("Gradual drift").disabled).toBe(true);
  });

  it("injects the chosen severity", () => {
    const onInject = vi.fn();
    render(<InjectPanel {...props} onInject={onInject} />);
    fireEvent.change(screen.getByLabelText("Stealthy bias severity"), { target: { value: "2" } });
    fireEvent.click(button("Stealthy bias"));
    expect(onInject).toHaveBeenCalledWith("stealth_bias", 2);
  });
});
