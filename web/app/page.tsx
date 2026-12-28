"use client";

import { AlertLog } from "@/components/AlertLog";
import { LayerPanel } from "@/components/LayerPanel";
import { Readouts } from "@/components/Readouts";
import { DEMO_CHANNEL, Replay, SessionChart } from "@/components/Replay";
import { Connected } from "@/lib/connection";

export default function FlightDeck() {
  return (
    <Connected>
      <h1 className="visually-hidden">Flight Deck</h1>
      <p className="note">
        {DEMO_CHANNEL} is the demo channel, picked for clarity. It is one channel and not
        representative; Bench has the results over every held-out channel.
      </p>
      <Replay from="event">
        {(live) => (
          <>
            <div className="deck">
              <div>
                <SessionChart live={live} height={320} />
              </div>
              <Readouts latest={live.frames.at(-1)} />
            </div>
            <div className="split">
              <LayerPanel latest={live.frames.at(-1)} />
              <AlertLog alerts={live.alerts} />
            </div>
          </>
        )}
      </Replay>
    </Connected>
  );
}
