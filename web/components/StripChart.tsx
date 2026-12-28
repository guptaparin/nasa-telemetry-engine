"use client";

import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

import type { FrameEvent } from "@/lib/api";
import { fixed, sequence } from "@/lib/format";
import { linear, linePath, paddedDomain, ticks, type Point, type Span } from "@/lib/scale";

export type SeriesKey = "value" | "prediction" | "clean";

/** A shaded run of frames: a labeled anomaly or an injected fault. */
export type Region = { start: number; end: number; kind: "label" | "fault"; text: string };

const NAMES: Record<SeriesKey, string> = {
  value: "Actual",
  prediction: "Predicted",
  clean: "Before injection",
};
const LEFT = 48;
const RIGHT = 8;
const TOP = 16;
const COMMANDS = 30;
const FOOT = 18;

type Props = {
  frames: FrameEvent[];
  domain: Span; // sequence numbers
  series: SeriesKey[];
  band?: boolean;
  commands?: boolean;
  events: Region[];
  height: number;
};

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  useEffect(() => {
    if (!ref.current || typeof ResizeObserver === "undefined") return;
    const watch = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setWidth(Math.round(entry.contentRect.width));
    });
    watch.observe(ref.current);
    return () => watch.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Native SVG strip chart. A missing value breaks its line; it is never drawn as zero. */
export function StripChart({ frames, domain, series, band, commands, events, height }: Props) {
  const [ref, width] = useWidth();
  const clip = useId();
  const [cursor, setCursor] = useState<number | null>(null); // a sequence number

  const bottom = height - FOOT - (commands ? COMMANDS : 0);
  const values: number[] = [];
  for (const f of frames) {
    for (const key of series) if (f[key] !== null) values.push(f[key]);
    if (band && f.band_low !== null && f.band_high !== null) {
      // a wide band must not squash the signal out of sight
      values.push(Math.max(f.band_low, f.value - 1), Math.min(f.band_high, f.value + 1));
    }
  }
  const yDomain = paddedDomain(values);
  const x = linear(domain, [LEFT, width - RIGHT]);
  const y = linear(yDomain, [bottom, TOP]);
  const round = (v: number) => Math.round(v * 10) / 10;
  const at = (seq: number, v: number | null): Point =>
    v === null ? null : [round(x(seq)), round(y(v))];

  // one closed shape per unbroken run of band
  const bands: string[] = [];
  let run: FrameEvent[] = [];
  const close = () => {
    if (run.length > 1) {
      const top = linePath(run.map((f) => at(f.seq, f.band_high)));
      const back = linePath([...run].reverse().map((f) => at(f.seq, f.band_low)));
      bands.push(`${top}L${back.slice(1)}Z`);
    }
    run = [];
  };
  if (band) for (const f of frames) if (f.band_low === null) close();
    else run.push(f);
  close();

  const latest = frames.at(-1);
  const label = latest
    ? `Telemetry strip chart. Sequence ${latest.seq}: value ${fixed(latest.value, 4)}, ` +
      (latest.prediction === null ? "no prediction yet" : `predicted ${fixed(latest.prediction, 4)}`) +
      (latest.alarm ? ", alarm" : "")
    : "Telemetry strip chart. No frames yet.";

  const index = cursor === null ? -1 : frames.findIndex((f) => f.seq === cursor);
  const hovered = index < 0 ? null : frames[index];

  const move = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const seq = linear([LEFT, width - RIGHT], domain)(e.clientX - box.left);
    let nearest: number | null = null;
    for (const f of frames) {
      if (nearest === null || Math.abs(f.seq - seq) < Math.abs(nearest - seq)) nearest = f.seq;
    }
    setCursor(nearest);
  };
  const key = (e: KeyboardEvent) => {
    if (e.key === "Escape") return setCursor(null);
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const step = e.key === "ArrowLeft" ? -1 : 1;
    const from = index < 0 ? frames.length : index;
    setCursor(frames[Math.min(Math.max(from + step, 0), frames.length - 1)]?.seq ?? null);
  };

  const rows = Math.max(1, ...frames.flatMap((f) => f.commands.map((c) => c + 1)));

  return (
    <div className="chart" ref={ref}>
      <div className="legend">
        {series.map((s) => (
          <span key={s} className={`key-${s}`}>
            {NAMES[s]}
          </span>
        ))}
        {band && <span className="key-band">Threshold band</span>}
        <span className="key-label">Labeled anomaly</span>
        {events.some((e) => e.kind === "fault") && <span className="key-fault">Injected fault</span>}
      </div>
      <div
        role="group"
        aria-label="Chart cursor: arrow keys move, Escape clears"
        tabIndex={0}
        onKeyDown={key}
        onBlur={() => setCursor(null)}
      >
        <svg
          role="img"
          aria-label={label}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          onPointerMove={move}
          onPointerLeave={() => setCursor(null)}
        >
          {ticks(yDomain, 4).map((v) => (
            <g key={v}>
              <line className="grid" x1={LEFT} x2={width - RIGHT} y1={y(v)} y2={y(v)} />
              <text x={LEFT - 6} y={y(v) + 4} textAnchor="end">
                {v}
              </text>
            </g>
          ))}
          {events
            .filter((e) => e.end >= domain[0] && e.start <= domain[1])
            .map((e) => {
              const from = x(Math.max(e.start, domain[0]));
              const to = x(Math.min(e.end, domain[1]));
              return (
                <g key={`${e.kind}-${e.start}`}>
                  <rect
                    className={`region-${e.kind}`}
                    x={from}
                    width={Math.max(to - from, 1)}
                    y={TOP}
                    height={bottom - TOP}
                  />
                  <text className={`edge-${e.kind}`} x={from + 2} y={e.kind === "label" ? 11 : TOP + 11}>
                    {e.text}
                  </text>
                </g>
              );
            })}
          <clipPath id={clip}>
            <rect x={LEFT} y={TOP} width={Math.max(width - LEFT - RIGHT, 0)} height={bottom - TOP} />
          </clipPath>
          <g clipPath={`url(#${clip})`}>
            {bands.map((d, i) => (
              <path key={i} className="band" d={d} />
            ))}
            {series.map((s) => (
              <path key={s} className={`line ${s}`} d={linePath(frames.map((f) => at(f.seq, f[s])))} />
            ))}
          </g>
          {frames
            .filter((f) => f.alarm)
            .map((f) => (
              <rect key={f.seq} className="alarm-mark" x={x(f.seq)} width={2} y={bottom - 5} height={5} />
            ))}
          {commands && (
            <g>
              <text x={LEFT - 6} y={bottom + COMMANDS / 2 + 4} textAnchor="end">
                CMD
              </text>
              {frames.flatMap((f) =>
                f.commands.map((c) => {
                  const top = bottom + 4 + (c / rows) * (COMMANDS - 10);
                  return (
                    <line
                      key={`${f.seq}-${c}`}
                      className="command"
                      x1={x(f.seq)}
                      x2={x(f.seq)}
                      y1={top}
                      y2={top + 4}
                    />
                  );
                }),
              )}
            </g>
          )}
          <text x={LEFT} y={height - 4}>
            {sequence(domain[0])}
          </text>
          <text x={width - RIGHT} y={height - 4} textAnchor="end">
            {sequence(domain[1])}
          </text>
          {hovered && (
            <line className="cursor" x1={x(hovered.seq)} x2={x(hovered.seq)} y1={TOP} y2={bottom} />
          )}
        </svg>
      </div>
      {hovered && (
        <div
          className="tooltip"
          role="tooltip"
          style={x(hovered.seq) > width / 2 ? { right: width - x(hovered.seq) + 10 } : { left: x(hovered.seq) + 10 }}
        >
          <div>SEQ {sequence(hovered.seq)}</div>
          {series.map((s) => (
            <div key={s}>
              {NAMES[s]} {fixed(hovered[s], 4)}
            </div>
          ))}
          {band && (
            <div>
              Band {fixed(hovered.band_low)} to {fixed(hovered.band_high)}
            </div>
          )}
          {hovered.alarm && <div className="alarm">ALARM {hovered.reasons.join(", ")}</div>}
        </div>
      )}
    </div>
  );
}
