import type { FrameEvent } from "@/lib/api";
import { fixed } from "@/lib/format";

type Word = "NOMINAL" | "ALARM" | "WARM-UP" | "NO DATA";
const TONE: Record<Word, string> = {
  NOMINAL: "dim",
  ALARM: "alarm",
  "WARM-UP": "caution",
  "NO DATA": "dim",
};

function Row({ name, word, score }: { name: string; word: Word; score?: number }) {
  return (
    <li>
      <span>{name}</span>
      <span className={`word ${TONE[word]}`}>{word}</span>
      <span>{score === undefined ? "—" : fixed(score, 2)}</span>
    </li>
  );
}

/** A layer scores 1.0 at its limit; the hybrid alarm also waits out the debounce. */
export function LayerPanel({ latest }: { latest: FrameEvent | undefined }) {
  const state = (on: boolean): Word => (!latest ? "NO DATA" : on ? "ALARM" : "NOMINAL");
  const layer = (score: number | undefined) => state((score ?? 0) >= 1);
  const warming = latest && latest.prediction === null;
  return (
    <section aria-label="Layers">
      <h2>LAYERS</h2>
      <ul className="layers">
        <Row name="L1 GUARDS" word={layer(latest?.scores.l1)} score={latest?.scores.l1} />
        <Row name="L2 STAT" word={layer(latest?.scores.l2)} score={latest?.scores.l2} />
        <Row
          name="L3 FORECAST"
          word={warming ? "WARM-UP" : layer(latest?.scores.l3)}
          score={warming ? undefined : latest?.scores.l3}
        />
        <Row name="HYBRID ALARM" word={state(Boolean(latest?.alarm))} />
        <Row name="STATIC LIMITS" word={state(Boolean(latest?.static_alarm))} />
      </ul>
    </section>
  );
}
