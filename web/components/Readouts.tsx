import type { FrameEvent } from "@/lib/api";
import { fixed, sequence, signed } from "@/lib/format";

export function Readouts({ latest }: { latest: FrameEvent | undefined }) {
  const warming = latest && latest.prediction === null;
  return (
    <dl className="readouts">
      <div>
        <dt>SEQ</dt>
        <dd>{latest ? sequence(latest.seq) : "—"}</dd>
      </div>
      <div>
        <dt>VALUE</dt>
        <dd>{signed(latest?.value)}</dd>
      </div>
      <div>
        <dt>PRED</dt>
        <dd className={warming ? "caution" : undefined}>
          {warming ? "WARM-UP" : signed(latest?.prediction)}
        </dd>
      </div>
      <div>
        <dt>ENGINE STEP</dt>
        <dd>{latest ? `${fixed(latest.step_ms)} ms` : "—"}</dd>
      </div>
    </dl>
  );
}
