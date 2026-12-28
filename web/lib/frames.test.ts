import { describe, expect, it } from "vitest";

import { FrameBuffer, trackFault, type FaultRun } from "@/lib/frames";
import { frame } from "@/test/fakes";

describe("FrameBuffer", () => {
  it("keeps the newest 600 frames, oldest first", () => {
    const buffer = new FrameBuffer();
    for (let i = 0; i < 1000; i++) buffer.push(frame(i));
    const held = buffer.toArray();
    expect(held).toHaveLength(600);
    expect([held[0].seq, held[599].seq]).toEqual([400, 999]);
  });
});

// the server counts fault frames from 0
const fault = (i: number) => ({ mode: "drift" as const, severity: 2, frame: i });
const run = (frames: ReturnType<typeof frame>[]) =>
  frames.reduce<FaultRun | null>((state, f, i) => trackFault(state, f, frames[i - 1]), null)!;

describe("trackFault", () => {
  it("counts frames from onset to each system's first new alarm", () => {
    const got = run([
      frame(10),
      frame(11, { fault: fault(0) }),
      frame(12, { fault: fault(1) }),
      frame(13, { fault: fault(2), alarm: true }),
      frame(14, { fault: fault(3), alarm: true, static_alarm: true }),
      frame(15),
    ]);
    expect(got).toMatchObject({ onset: 11, last: 14, done: true });
    expect(got.hybrid).toEqual({ detected: 2, already: false });
    expect(got.static).toEqual({ detected: 3, already: false });
  });

  it("does not credit an alarm that was on before the fault began", () => {
    const got = run([frame(10, { alarm: true }), frame(11, { fault: fault(0), alarm: true }), frame(12)]);
    expect(got.hybrid).toEqual({ detected: null, already: true });
    expect(got.static).toEqual({ detected: null, already: false });
  });

  it("ignores an alarm that fires after the fault window", () => {
    const got = run([frame(10), frame(11, { fault: fault(0) }), frame(12, { alarm: true })]);
    expect(got.done).toBe(true);
    expect(got.hybrid.detected).toBeNull();
  });
});
