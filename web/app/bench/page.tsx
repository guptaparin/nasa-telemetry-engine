"use client";

import { AblationTable } from "@/components/AblationTable";
import { EdgeTable } from "@/components/EdgeTable";
import { FaultMatrix } from "@/components/FaultMatrix";
import { Provenance } from "@/components/Provenance";
import { StatusState } from "@/components/StatusState";
import { ThreadSweep } from "@/components/ThreadSweep";
import { Connected } from "@/lib/connection";
import type { Campaign, EdgeBench, ProvenanceFile, TestEval } from "@/lib/results";
import { useResource } from "@/lib/useResource";

export default function Bench() {
  return (
    <Connected>
      <h1 className="visually-hidden">Benchmark and Edge Lab</h1>
      <Results />
    </Connected>
  );
}

/** Each file loads on its own, so one missing artifact leaves the others readable. */
function Results() {
  const test = useResource<TestEval>("/api/results/test_eval");
  const faults = useResource<Campaign>("/api/results/fault_campaign");
  const edge = useResource<EdgeBench>("/api/results/edge_bench");
  const provenance = useResource<ProvenanceFile>("/api/results/provenance");
  return (
    <>
      {test.state === "ready" ? <AblationTable data={test.data} /> : <StatusState {...test} />}
      {faults.state === "ready" ? <FaultMatrix data={faults.data} /> : <StatusState {...faults} />}
      {edge.state === "ready" ? (
        <>
          <EdgeTable data={edge.data} />
          <ThreadSweep data={edge.data} />
        </>
      ) : (
        <StatusState {...edge} />
      )}
      {provenance.state !== "ready" && <StatusState {...provenance} />}
      <Provenance
        provenance={provenance.state === "ready" ? provenance.data : undefined}
        evalRuns={test.state === "ready" ? test.data.test_runs : undefined}
        campaignRuns={faults.state === "ready" ? faults.data.test_runs : undefined}
      />
    </>
  );
}
