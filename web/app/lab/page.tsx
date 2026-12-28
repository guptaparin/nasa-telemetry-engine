"use client";

import { CompareLanes } from "@/components/CompareLanes";
import { InjectPanel } from "@/components/InjectPanel";
import { Replay, SessionChart } from "@/components/Replay";
import { Connected } from "@/lib/connection";
import { CAPACITY } from "@/lib/frames";

export default function Lab() {
  return (
    <Connected>
      <h1 className="visually-hidden">Fault and Spoofing Lab</h1>
      <p className="note">
        Injected faults are simulations, not recorded attacks. They change what the engine sees in
        this session and nothing else.
      </p>
      <Replay from="beginning">
        {(live) => {
          const first = live.frames[0]?.seq ?? 0;
          return (
            <>
              <InjectPanel
                streaming={live.status === "streaming"}
                busy={Boolean(live.fault && !live.fault.done)}
                received={live.received}
                replayAfter={live.info?.replay_after}
                onInject={live.inject}
              />
              <div className="section">
                <SessionChart live={live} height={300} />
              </div>
              <CompareLanes
                frames={live.frames}
                domain={[first, first + CAPACITY - 1]}
                fault={live.fault}
              />
            </>
          );
        }}
      </Replay>
    </Connected>
  );
}
