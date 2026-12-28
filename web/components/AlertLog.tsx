import type { AlertEvent } from "@/lib/api";
import { fixed, sequence } from "@/lib/format";

/** Which layer a reason belongs to, and which score it carries. */
function describe(alert: AlertEvent) {
  const reason = alert.reasons[0] ?? "";
  if (alert.system === "static") return { layer: "STATIC", reason, score: alert.scores.static };
  if (reason === "forecast") return { layer: "L3", reason, score: alert.scores.l3 };
  if (reason === "statistical") return { layer: "L2", reason, score: alert.scores.l2 };
  if (reason === "invalid_value" || reason === "sequence_gap") {
    return { layer: "INPUT", reason, score: alert.fused };
  }
  return { layer: "L1", reason, score: alert.scores.l1 };
}

export function AlertLog({ alerts }: { alerts: AlertEvent[] }) {
  return (
    <section aria-label="Alert log">
      <h2>ALERT LOG</h2>
      {alerts.length === 0 ? (
        <p className="dim">No alerts in this session.</p>
      ) : (
        <ul className="log">
          {alerts.map((alert) => {
            const { layer, reason, score } = describe(alert);
            const also = alert.reasons.slice(1);
            return (
              <li key={`${alert.system}-${alert.seq}`}>
                <span>{sequence(alert.seq)}</span>
                <span className="alarm">{layer}</span>
                <span>
                  {reason.replace("_", " ").toUpperCase()}
                  {also.length > 0 && <span className="dim"> +{also.join(", ")}</span>}
                </span>
                <span>score {fixed(score, 2)}</span>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
