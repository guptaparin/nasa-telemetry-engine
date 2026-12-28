import type { FrameEvent, Mode, System } from "@/lib/api";

export const CAPACITY = 600;

/** The newest frames of a stream, oldest first, in fixed memory. */
export class FrameBuffer {
  private held: FrameEvent[] = [];
  private next = 0;

  constructor(readonly capacity = CAPACITY) {}

  push(frame: FrameEvent) {
    if (this.held.length < this.capacity) this.held.push(frame);
    else this.held[this.next] = frame;
    this.next = (this.next + 1) % this.capacity;
  }

  toArray(): FrameEvent[] {
    if (this.held.length < this.capacity) return [...this.held];
    return [...this.held.slice(this.next), ...this.held.slice(0, this.next)];
  }
}

export type Detection = { detected: number | null; already: boolean };

export type FaultRun = {
  mode: Mode;
  severity: number;
  onset: number;
  last: number;
  done: boolean;
} & Record<System, Detection>;

const alarmOf = (frame: FrameEvent | undefined, system: System) =>
  Boolean(system === "hybrid" ? frame?.alarm : frame?.static_alarm);

/**
 * Follows the latest injected fault. A system detects it at its first alarm that switches on
 * inside the fault window. The live view has no clean copy to pair against, so an alarm that
 * was already on at onset is reported as such and credited with nothing.
 */
export function trackFault(
  run: FaultRun | null,
  frame: FrameEvent,
  previous: FrameEvent | undefined,
): FaultRun | null {
  if (!frame.fault) return run && !run.done ? { ...run, done: true } : run;
  let next = run;
  if (!next || next.done || frame.fault.frame === 0) {
    const fresh = (system: System) => ({ detected: null, already: alarmOf(previous, system) });
    next = {
      mode: frame.fault.mode,
      severity: frame.fault.severity,
      onset: frame.seq,
      last: frame.seq,
      done: false,
      hybrid: fresh("hybrid"),
      static: fresh("static"),
    };
  }
  const seen = (system: System): Detection => {
    const got = next[system];
    const switchedOn = alarmOf(frame, system) && !alarmOf(previous, system);
    return got.detected === null && switchedOn ? { ...got, detected: frame.seq - next.onset } : got;
  };
  return { ...next, last: frame.seq, hybrid: seen("hybrid"), static: seen("static") };
}
