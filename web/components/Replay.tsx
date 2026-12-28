"use client";

// The channel, speed and session controls that the Flight Deck and the Fault Lab share.
import { useState, type ReactNode } from "react";

import { ChannelPicker, splitName } from "@/components/ChannelPicker";
import { StatusState } from "@/components/StatusState";
import { StripChart, type Region, type SeriesKey } from "@/components/StripChart";
import type { ChannelInfo } from "@/lib/api";
import { CAPACITY } from "@/lib/frames";
import { useResource } from "@/lib/useResource";
import { useSession } from "@/lib/useSession";

export const DEMO_CHANNEL = "A-4"; // picked for clarity; the views say so
const LEAD = 300; // frames shown before the labeled event, enough to finish warm-up
const SPEEDS = [10, 50, 200]; // frames per second

export type Live = ReturnType<typeof useSession> & { channel: ChannelInfo };

/** Loads the channel list, then hands the chosen channel to a fresh view of a live session. */
export function Replay({
  from,
  children,
}: {
  from: "event" | "beginning";
  children: (live: Live) => ReactNode;
}) {
  const result = useResource<{ channels: ChannelInfo[] }>("/api/channels");
  if (result.state !== "ready") return <StatusState {...result} />;
  return (
    <Session channels={result.data.channels} from={from}>
      {children}
    </Session>
  );
}

function Session({
  channels,
  from,
  children,
}: {
  channels: ChannelInfo[];
  from: "event" | "beginning";
  children: (live: Live) => ReactNode;
}) {
  const demo =
    channels.find((c) => c.id === DEMO_CHANNEL) ??
    channels.find((c) => c.split === "test") ??
    channels[0];
  const [chosen, setChosen] = useState(demo.id);
  const [speed, setSpeed] = useState(50);
  const channel = channels.find((c) => c.id === chosen) ?? demo;
  const start = from === "event" ? Math.max((channel.events[0]?.start ?? 0) - LEAD, 0) : 0;
  const session = useSession({ channel: channel.id, start, speed });
  const running = session.status === "connecting" || session.status === "streaming";

  return (
    <>
      <div className="toolbar">
        <ChannelPicker channels={channels} selected={channel.id} onSelect={setChosen} />
        <label>
          Speed
          <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s} Hz
              </option>
            ))}
          </select>
        </label>
        {running ? (
          <button onClick={session.stop}>Stop</button>
        ) : (
          <button onClick={() => session.start(channel.id, start, speed)}>Restart</button>
        )}
        <span className={`badge badge-${channel.split}`}>{splitName(channel.split)}</span>
        <span className="dim" aria-live="polite">
          {STATUS[session.status]}
        </span>
        <span className="dim">{channels.length} labeled channels (P-2 has two label rows)</span>
      </div>
      {session.error && (
        <p className="note alarm" role="alert">
          {session.error}
        </p>
      )}
      {children({ ...session, channel })}
    </>
  );
}

const STATUS = {
  idle: "",
  connecting: "Connecting",
  streaming: "Streaming",
  ended: "Stream ended",
  stopped: "Stopped",
  error: "Not started",
  disconnected: "Disconnected",
};

/** The live strip chart: the channel's labeled events, plus the latest injected fault. */
export function SessionChart({ live, height }: { live: Live; height: number }) {
  const first = live.frames[0]?.seq ?? live.info?.start ?? 0;
  const regions: Region[] = live.channel.events.map((e) => ({
    start: e.start,
    end: e.end,
    kind: "label",
    text: `LABELED ${e.class.toUpperCase()}`,
  }));
  if (live.fault) {
    const { onset, last, mode } = live.fault;
    regions.push({ start: onset, end: last, kind: "fault", text: mode.replace("_", " ").toUpperCase() });
  }
  const injected = live.frames.some((f) => f.fault);
  const series: SeriesKey[] = injected ? ["clean", "value", "prediction"] : ["value", "prediction"];
  return (
    <StripChart
      frames={live.frames}
      domain={[first, first + CAPACITY - 1]}
      series={series}
      band
      commands
      events={regions}
      height={height}
    />
  );
}
