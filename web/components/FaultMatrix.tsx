import { difference, Value } from "@/components/Value";
import { fixed } from "@/lib/format";
import { modeName, type Campaign } from "@/lib/results";

export function FaultMatrix({ data }: { data: Campaign }) {
  const systems = ["hybrid", "static"] as const;
  return (
    <section className="section">
      <h2>FAULT AND SPOOFING MATRIX</h2>
      <p className="dim">
        Simulated faults on {data.channels.length} held-out channels, scored against a clean copy of
        the same run. No-op injections changed too little to count and are left out of the rate. The
        replay guard can act on {data.replay_guard.eligible} of {data.replay_guard.channels} channels.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Fault</th>
              <th>Severity</th>
              <th>Hybrid detected</th>
              <th>Static detected</th>
              <th>Hybrid − static</th>
              <th>Hybrid delay median / p90</th>
              <th>Static delay median / p90</th>
              <th>Hybrid flat / non-flat</th>
              <th>Static flat / non-flat</th>
              <th>No-op</th>
            </tr>
          </thead>
          <tbody>
            {data.cells.map((cell) => (
              <tr key={`${cell.mode}-${cell.severity}`}>
                <th scope="row">{modeName(cell.mode)}</th>
                <td>{cell.severity}</td>
                {systems.map((s) => (
                  <Value key={s} value={cell[s].rate} ci={cell[s].rate_ci95} />
                ))}
                <td>
                  <span>{difference(cell.hybrid_minus_static.difference)}</span>
                  <small>
                    {cell.hybrid_minus_static.ci95.map((x) => difference(x)).join(" to ")}
                  </small>
                </td>
                {systems.map((s) => (
                  <td key={s}>{`${fixed(cell[s].delay_median, 1)} / ${fixed(cell[s].delay_p90, 1)}`}</td>
                ))}
                {systems.map((s) => (
                  <td key={s}>{`${fixed(cell[s].flat.rate)} / ${fixed(cell[s].non_flat.rate)}`}</td>
                ))}
                <td>
                  {cell.noop} of {cell.trials}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>False alarms on the clean copies</h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>System</th>
              <th>False alarms /1k</th>
              <th>Alarm duty</th>
            </tr>
          </thead>
          <tbody>
            {systems.map((s) => (
              <tr key={s}>
                <th scope="row">{s === "hybrid" ? "Hybrid" : "Static-only"}</th>
                <Value value={data.false_alarms[s].fa_per_1000} ci={data.false_alarms[s].fa_per_1000_ci95} />
                <Value value={data.false_alarms[s].duty} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
