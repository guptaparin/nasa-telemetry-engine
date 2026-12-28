"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  ApiError,
  createSession,
  deleteSession,
  injectFault,
  sessionEventsUrl,
  type AlertEvent,
  type FrameEvent,
  type Mode,
  type StatusEvent,
} from "@/lib/api";
import { FrameBuffer, trackFault, type FaultRun } from "@/lib/frames";

const MAX_ALERTS = 100;

export type SessionStatus =
  | "idle"
  | "connecting"
  | "streaming"
  | "ended"
  | "stopped"
  | "error"
  | "disconnected";

export type Request = { channel: string; start: number; speed: number };

type State = {
  status: SessionStatus;
  error: string | null;
  info: StatusEvent | null;
  frames: FrameEvent[];
  received: number; // frames this session, which is the history a replay can draw from
  alerts: AlertEvent[];
  fault: FaultRun | null;
};

const EMPTY: State = {
  status: "idle",
  error: null,
  info: null,
  frames: [],
  received: 0,
  alerts: [],
  fault: null,
};

type Attempt = { cancelled: boolean; id: string | null; source: EventSource | null };

// Shared by every hook instance, so a page change releases one session before it asks for the next.
let queue: Promise<unknown> = Promise.resolve();

/**
 * Free the backend slot and close the stream. Safe to call twice. The DELETE goes first: closing
 * the stream makes the server free the slot by itself, and the DELETE would then answer 404.
 */
function release(attempt: Attempt) {
  attempt.cancelled = true;
  const { id, source } = attempt;
  attempt.id = attempt.source = null;
  if (!id) return source?.close();
  queue = Promise.all([queue, deleteSession(id).finally(() => source?.close())]);
}

/** One live replay session. Pass a request to start it on mount. */
export function useSession(auto?: Request) {
  const [state, setState] = useState<State>(EMPTY);
  const current = useRef<Attempt | null>(null);
  const redraw = useRef(0);

  const abandon = useCallback(() => {
    cancelAnimationFrame(redraw.current);
    redraw.current = 0;
    if (current.current) release(current.current);
  }, []);

  const start = useCallback(
    (channel: string, from: number, speed: number) => {
      abandon();
      const attempt: Attempt = { cancelled: false, id: null, source: null };
      current.current = attempt;
      const buffer = new FrameBuffer();
      let received = 0;
      let fault: FaultRun | null = null;
      let previous: FrameEvent | undefined;
      setState({ ...EMPTY, status: "connecting" });

      // one redraw per animation frame, however fast the frames arrive
      const draw = () => {
        redraw.current = 0;
        setState((s) => ({ ...s, frames: buffer.toArray(), received, fault }));
      };
      const fail = (status: SessionStatus, error: string | null) => {
        release(attempt);
        setState({ ...EMPTY, status, error });
      };

      const open = async () => {
        if (attempt.cancelled) return;
        try {
          const { session_id } = await createSession(channel, from, speed);
          if (attempt.cancelled) {
            await deleteSession(session_id);
            return;
          }
          attempt.id = session_id;
          const source = new EventSource(sessionEventsUrl(session_id));
          attempt.source = source;
          const on = <T>(name: string, handle: (data: T) => void) =>
            source.addEventListener(name, (e) => {
              if (!attempt.cancelled) handle(JSON.parse((e as MessageEvent).data) as T);
            });
          on<StatusEvent>("status", (info) =>
            setState((s) => ({ ...s, status: "streaming", info })),
          );
          on<FrameEvent>("frame", (frame) => {
            buffer.push(frame);
            received += 1;
            fault = trackFault(fault, frame, previous);
            previous = frame;
            redraw.current ||= requestAnimationFrame(draw);
          });
          on<AlertEvent>("alert", (alert) =>
            setState((s) => ({ ...s, alerts: [alert, ...s.alerts].slice(0, MAX_ALERTS) })),
          );
          on("end", () => {
            cancelAnimationFrame(redraw.current);
            draw();
            attempt.id = null; // the server freed the slot when its stream ran out
            release(attempt);
            setState((s) => ({ ...s, status: "ended" }));
          });
          // EventSource would retry a lost session for ever; give up and say so instead
          source.onerror = () => {
            if (!attempt.cancelled) fail("disconnected", "the stream was lost");
          };
        } catch (error) {
          if (attempt.cancelled) return;
          const offline = error instanceof ApiError && error.status === null;
          fail(offline ? "disconnected" : "error", (error as Error).message);
        }
      };
      queue = queue.then(open);
    },
    [abandon],
  );

  const stop = useCallback(() => {
    abandon();
    setState((s) => ({ ...s, status: "stopped" }));
  }, [abandon]);

  const inject = useCallback(async (mode: Mode, severity: number) => {
    const id = current.current?.id;
    if (!id) return;
    setState((s) => ({ ...s, error: null }));
    try {
      await injectFault(id, mode, severity);
    } catch (error) {
      setState((s) => ({ ...s, error: (error as Error).message }));
    }
  }, []);

  const { channel, start: from, speed } = auto ?? {};
  useEffect(() => {
    if (channel !== undefined && from !== undefined && speed !== undefined) {
      start(channel, from, speed);
    }
    return abandon;
  }, [channel, from, speed, start, abandon]);

  useEffect(() => {
    // a closing or reloading tab does not unmount; let the slot go here
    const leave = () => {
      if (!current.current) return;
      abandon();
      setState((s) => ({ ...s, status: "stopped" }));
    };
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, [abandon]);

  return { ...state, start, stop, inject };
}
