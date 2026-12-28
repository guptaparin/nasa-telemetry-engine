"use client";

import { useState } from "react";

import { MODES, type Mode } from "@/lib/api";

type Props = {
  streaming: boolean;
  busy: boolean; // a fault is running
  received: number;
  replayAfter: number | undefined;
  onInject: (mode: Mode, severity: number) => void;
};

const middle = Object.fromEntries(MODES.map((m) => [m.mode, m.severities[m.severities.length >> 1]]));

export function InjectPanel({ streaming, busy, received, replayAfter, onInject }: Props) {
  const [severity, setSeverity] = useState<Record<string, number>>(middle);
  return (
    <section className="section" aria-label="Inject a fault">
      <h2>INJECT A FAULT</h2>
      <div className="inject">
        {MODES.map(({ mode, label, unit, severities }) => {
          const short = mode === "replay" && (replayAfter === undefined || received < replayAfter);
          return (
            <div key={mode}>
              <button
                disabled={!streaming || busy || received === 0 || short}
                onClick={() => onInject(mode, severity[mode])}
              >
                {label}
              </button>
              {severities.length > 1 && (
                <label>
                  {unit}
                  <select
                    aria-label={`${label} severity`}
                    value={severity[mode]}
                    onChange={(e) => setSeverity((s) => ({ ...s, [mode]: Number(e.target.value) }))}
                  >
                    {severities.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {short && replayAfter !== undefined && (
                <span className="dim">
                  needs {replayAfter} frames of history ({received} so far)
                </span>
              )}
            </div>
          );
        })}
      </div>
      <p className="dim">
        The fault changes the telemetry only; commands continue. Static limits cannot see a stealthy
        bias by construction, because it is clipped to stay inside them.
      </p>
    </section>
  );
}
