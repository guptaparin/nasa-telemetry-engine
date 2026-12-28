import type { FrameEvent, System } from "@/lib/api";
import type { FaultRun } from "@/lib/frames";
import type { Span } from "@/lib/scale";

const LANES: { system: System; name: string }[] = [
  { system: "hybrid", name: "Hybrid" },
  { system: "static", name: "Static-Only" },
];

function verdict(fault: FaultRun | null, system: System): [string, string] {
  if (!fault) return ["No fault injected", "dim"];
  const { detected, already } = fault[system];
  if (detected !== null) return [`DETECTED after ${detected} frames`, "alarm"];
  if (!fault.done) return ["Watching", "caution"];
  if (already) return ["Already alarming at onset, no new alarm", "caution"];
  return ["NOT DETECTED", "caution"];
}

type Props = { frames: FrameEvent[]; domain: Span; fault: FaultRun | null };

/** One alarm lane per system, on the same axis as the strip chart above. */
export function CompareLanes({ frames, domain: [lo, hi], fault }: Props) {
  const percent = (seq: number) => `${(100 * (seq - lo)) / (hi - lo)}%`;
  const width = (frameCount: number) => `${(100 * frameCount) / (hi - lo)}%`;
  return (
    <section className="section" aria-label="Hybrid against static limits">
      <h2>HYBRID AGAINST STATIC-ONLY</h2>
      {LANES.map(({ system, name }) => {
        const [text, tone] = verdict(fault, system);
        const alarms = frames.filter((f) => (system === "hybrid" ? f.alarm : f.static_alarm));
        return (
          <div className="lane" role="group" aria-label={name} key={system}>
            <div className="lane-head">
              <span>{name}</span>
              <strong className={tone} aria-live="polite">
                {text}
              </strong>
            </div>
            <div className="lane-plot">
              <svg aria-hidden="true">
                <line className="axis" x1="0" x2="100%" y1="27" y2="27" />
                {fault && fault.last >= lo && (
                  <rect
                    className="window"
                    x={percent(Math.max(fault.onset, lo))}
                    width={width(fault.last - Math.max(fault.onset, lo) + 1)}
                    y="0"
                    height="28"
                  />
                )}
                {alarms.map((f) => (
                  <rect key={f.seq} className="on" x={percent(f.seq)} width="2" y="6" height="16" />
                ))}
              </svg>
            </div>
          </div>
        );
      })}
      <p className="dim">
        The live view has no clean copy to compare against, so time-to-detect counts from onset to the
        first alarm that switches on during the fault. Bench reports the paired scoring.
      </p>
    </section>
  );
}
