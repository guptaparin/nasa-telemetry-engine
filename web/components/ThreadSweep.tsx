import { fixed } from "@/lib/format";
import type { EdgeBench, Timing } from "@/lib/results";
import { linear, linePath, type Point } from "@/lib/scale";

const W = 340;
const H = 180;
const SERIES = [
  { precision: "fp32", name: "FP32", line: "value", shift: -3 },
  { precision: "int8", name: "INT8", line: "prediction", shift: 3 },
] as const;

type Sweep = Record<"fp32" | "int8", { threads: Record<string, Timing> }>;

function Panel({ title, sweep, top }: { title: string; sweep: Sweep; top: number }) {
  const counts = Object.keys(sweep.fp32.threads).sort((a, b) => Number(a) - Number(b));
  const x = linear([0, Math.max(counts.length - 1, 1)], [52, W - 16]);
  const y = linear([0, top], [H - 24, 8]);
  const label =
    `${title}, p95 in ms by ONNX threads. ` +
    counts
      .map(
        (n) =>
          `${n} ${n === "1" ? "thread" : "threads"}: ` +
          SERIES.map((s) => `${s.name} ${fixed(sweep[s.precision].threads[n].median.p95_ms)} ms`).join(", "),
      )
      .join(". ");
  return (
    <figure className="chart">
      <figcaption>{title}</figcaption>
      <svg role="img" aria-label={label} viewBox={`0 0 ${W} ${H}`}>
        {[0, top / 2, top].map((v) => (
          <g key={v}>
            <line className="grid" x1={52} x2={W - 16} y1={y(v)} y2={y(v)} />
            <text x={46} y={y(v) + 4} textAnchor="end">
              {fixed(v, 2)}
            </text>
          </g>
        ))}
        {counts.map((n, i) => (
          <text key={n} x={x(i)} y={H - 8} textAnchor="middle">
            {n}
          </text>
        ))}
        {SERIES.map((s) => {
          const at = (i: number, v: number): Point => [x(i) + s.shift, y(v)];
          return (
            <g key={s.precision} className={`sweep ${s.precision}`}>
              <path
                className={`line ${s.line}`}
                d={linePath(counts.map((n, i) => at(i, sweep[s.precision].threads[n].median.p95_ms)))}
              />
              {counts.map((n, i) => {
                const t = sweep[s.precision].threads[n];
                return (
                  <g key={n}>
                    <line
                      className="whisker"
                      x1={x(i) + s.shift}
                      x2={x(i) + s.shift}
                      y1={y(t.range.p95_ms[0])}
                      y2={y(t.range.p95_ms[1])}
                    />
                    <circle cx={x(i) + s.shift} cy={y(t.median.p95_ms)} r={4}>
                      <title>{`${s.name}, ${n} threads: ${fixed(t.median.p95_ms)} ms (${fixed(t.range.p95_ms[0])} to ${fixed(t.range.p95_ms[1])})`}</title>
                    </circle>
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

/** p95 against ONNX thread count, one small panel per spacecraft, each scope on one shared axis. */
export function ThreadSweep({ data }: { data: EdgeBench }) {
  const scopes = [
    { name: "Model alone", models: data.model.models as Record<string, Sweep> },
    { name: "Engine", models: data.engine.models as Record<string, Sweep> },
  ];
  return (
    <section className="section">
      <h2>THREAD SWEEP</h2>
      <p className="dim">
        p95 per frame in ms against ONNX intra-op threads. Dots are medians over repeats; bars show
        the range. Each row of panels shares one axis.
      </p>
      <div className="legend">
        <span className="key-value">FP32</span>
        <span className="key-prediction">INT8</span>
      </div>
      {scopes.map(({ name, models }) => {
        const top = Math.max(
          ...Object.values(models).flatMap((m) =>
            SERIES.flatMap((s) => Object.values(m[s.precision].threads).map((t) => t.range.p95_ms[1])),
          ),
        );
        return (
          <div className="sweeps" key={name}>
            {Object.entries(models).map(([spacecraft, sweep]) => (
              <Panel
                key={spacecraft}
                title={`${name}, ${spacecraft.toUpperCase()}`}
                sweep={sweep}
                top={top * 1.1}
              />
            ))}
          </div>
        );
      })}
    </section>
  );
}
