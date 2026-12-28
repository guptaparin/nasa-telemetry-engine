import { Value } from "@/components/Value";
import { fixed } from "@/lib/format";
import type { EdgeBench } from "@/lib/results";

const PRECISIONS = ["fp32", "int8"] as const;

export const machine = ({ cpu, os, power, repeats }: EdgeBench["model"] | EdgeBench["engine"]) =>
  `${cpu}, ${os}, ${power.on_ac ? "on AC" : "on battery"}, ${power.mode}, median of ${repeats} repeats`;

export function EdgeTable({ data }: { data: EdgeBench }) {
  const spacecraft = Object.keys(data.model.models);
  return (
    <section className="section">
      <h2>FP32 AGAINST INT8</h2>
      <p className="dim">
        One ONNX thread. {machine(data.model)}. Detection accuracy for each precision is in the
        ablation rows above.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>File KB</th>
              <th>Validation Huber</th>
              <th>Model p50 ms</th>
              <th>Model p95 ms</th>
              <th>Model p99 ms</th>
              <th>Process MB</th>
              <th>Engine p95 ms</th>
              <th>Engine state bytes</th>
            </tr>
          </thead>
          <tbody>
            {spacecraft.flatMap((s) =>
              PRECISIONS.map((p) => {
                const model = data.model.models[s][p];
                const engine = data.engine.models[s][p];
                const t = model.threads["1"];
                return (
                  <tr key={`${s}-${p}`}>
                    <th scope="row">{`${s.toUpperCase()} ${p.toUpperCase()}`}</th>
                    <Value value={model.file_kb} digits={1} />
                    <Value value={data.model.export[s][`${p}_val_huber`]} digits={4} />
                    <Value value={t.median.p50_ms} />
                    <Value value={t.median.p95_ms} />
                    <Value value={t.median.p99_ms} />
                    <Value value={t.rss_mb} digits={1} />
                    <Value value={engine.threads["1"].median.p95_ms} />
                    <td>{engine.state_bytes.toLocaleString("en-US")}</td>
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </div>
      <h3>INT8 output against FP32 output, in scale units</h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Spacecraft</th>
              <th>Mean |difference|</th>
              <th>p99</th>
              <th>Max</th>
            </tr>
          </thead>
          <tbody>
            {spacecraft.map((s) => {
              const d = data.model.export[s].int8_vs_fp32_abs;
              return (
                <tr key={s}>
                  <th scope="row">{s.toUpperCase()}</th>
                  <td>{fixed(d.mean)}</td>
                  <td>{fixed(d.p99)}</td>
                  <td>{fixed(d.max)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p>
        Full engine p95 is {data.engine.within_budget ? "within" : "over"} the{" "}
        {data.engine.budget_p95_ms} ms budget. {machine(data.engine)}.
      </p>
    </section>
  );
}
