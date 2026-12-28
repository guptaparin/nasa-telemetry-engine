import { difference, Value } from "@/components/Value";
import { fixed } from "@/lib/format";
import { nameOf, type Metrics, type TestEval, type Variant } from "@/lib/results";

const COLUMNS: { key: keyof Metrics; head: string; digits?: number }[] = [
  { key: "event_recall", head: "Event recall" },
  { key: "event_precision", head: "Precision" },
  { key: "event_f1", head: "Event F1" },
  { key: "range_f1", head: "Range F1" },
  { key: "pr_auc", head: "PR-AUC" },
  { key: "delay_median", head: "Delay median", digits: 0 },
  { key: "delay_p90", head: "Delay p90", digits: 0 },
  { key: "fa_per_1000", head: "False alarms /1k" },
  { key: "duty", head: "Alarm duty" },
];

const GROUPS = [
  { key: "SMAP", head: "SMAP" },
  { key: "MSL", head: "MSL" },
  { key: "flat", head: "Flat train" },
  { key: "non_flat", head: "Non-flat train" },
] as const;

function held({ budget_held }: Variant) {
  const over = [
    !budget_held.fa_per_1000 && "false alarms",
    !budget_held.duty && "duty",
  ].filter(Boolean);
  return over.length ? `over: ${over.join(", ")}` : "held";
}

export function AblationTable({ data }: { data: TestEval }) {
  const variants = Object.entries(data.variants);
  const served = `hybrid_${data.served_model}`;
  const first = variants[0][1].all;
  const rowClass = (name: string) => (name === served ? "served" : undefined);
  const name = (key: string) => (
    <th scope="row">{nameOf(key)}</th>
  );

  return (
    <section className="section">
      <h2>ABLATION ON HELD-OUT CHANNELS</h2>
      <p className="dim">
        {data.channels.length} channels, {first.events} labeled events. 95% intervals:{" "}
        {data.intervals.method}, {data.intervals.resamples} resamples. A random score would reach a
        PR-AUC of {fixed(first.prevalence)}. Delays are in frames, over detected events only, so read
        them beside recall. Budget tuned on dev: false-alarm events per
        1,000 frames at most {data.budget.fa_per_1000}, alarm duty at most {fixed(data.budget.duty)}.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Variant</th>
              {COLUMNS.map((c) => (
                <th key={c.key}>{c.head}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {variants.map(([key, v]) => (
              <tr key={key} className={rowClass(key)}>
                {name(key)}
                {COLUMNS.map((c) => (
                  <Value
                    key={c.key}
                    value={v.all[c.key] as number | null}
                    ci={v.all.ci95[c.key]}
                    digits={c.digits}
                  />
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Whether the dev budget held on test</h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Variant</th>
              <th>Budget on test</th>
              <th>Channels in alarm over half the time</th>
              <th>Events on those channels</th>
            </tr>
          </thead>
          <tbody>
            {variants.map(([key, v]) => (
              <tr key={key} className={rowClass(key)}>
                {name(key)}
                <td className={held(v) === "held" ? undefined : "caution"}>{held(v)}</td>
                <td>{v.always_on_channels.join(", ") || "none"}</td>
                <td>{v.events_in_always_on_channels}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Event recall by spacecraft, train flatness and anomaly class</h3>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Variant</th>
              {GROUPS.map((g) => (
                <th key={g.key}>
                  {g.head} ({variants[0][1].breakdown[g.key].events})
                </th>
              ))}
              <th>Point ({variants[0][1].by_class.point.events})</th>
              <th>Contextual ({variants[0][1].by_class.contextual.events})</th>
            </tr>
          </thead>
          <tbody>
            {variants.map(([key, v]) => (
              <tr key={key} className={rowClass(key)}>
                {name(key)}
                {GROUPS.map((g) => (
                  <Value
                    key={g.key}
                    value={v.breakdown[g.key].event_recall}
                    ci={v.breakdown[g.key].ci95.event_recall}
                  />
                ))}
                <Value value={v.by_class.point.recall} ci={v.by_class.point.recall_ci95} />
                <Value value={v.by_class.contextual.recall} ci={v.by_class.contextual.recall_ci95} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>TCN against the last-value forecaster</h3>
      <p className="dim">
        TCN minus last value. An interval that includes zero shows no difference. More is better,
        except for false alarms and duty.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Metric</th>
              {Object.keys(data.versus_last_value).map((k) => (
                <th key={k}>{nameOf(k)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.keys(Object.values(data.versus_last_value)[0] ?? {}).map((metric) => (
              <tr key={metric}>
                <th scope="row">{COLUMNS.find((c) => c.key === metric)?.head ?? metric}</th>
                {Object.entries(data.versus_last_value).map(([k, m]) => (
                  <td key={k}>
                    <span>{difference(m[metric].difference)}</span>
                    <small>{`${difference(m[metric].ci95[0])} to ${difference(m[metric].ci95[1])}`}</small>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="footnote">
        {data.footnote_legacy_pa_f1.note}{" "}
        {Object.entries(data.footnote_legacy_pa_f1.values)
          .map(([k, v]) => `${nameOf(k)} ${fixed(v)}`)
          .join("; ")}
        .
      </p>
    </section>
  );
}
