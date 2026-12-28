import type { ProvenanceFile, Run } from "@/lib/results";

function Ledger({ name, runs }: { name: string; runs: Run[] }) {
  return (
    <>
      <h3>
        {name}: {runs.length} {runs.length === 1 ? "run" : "runs"}
      </h3>
      <div className="scroll">
        <table className="hashes">
          <thead>
            <tr>
              <th>Run</th>
              <th>Time (UTC)</th>
              <th>Commit</th>
              <th>Config SHA-256</th>
              <th>Reason</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.run}>
                <th scope="row">{r.run}</th>
                <td>{r.time}</td>
                <td>{r.commit.slice(0, 12)}</td>
                <td>{r.config_sha256.slice(0, 12)}</td>
                <td>{r.reason ?? "first run"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

type Props = { provenance?: ProvenanceFile; evalRuns?: Run[]; campaignRuns?: Run[] };

export function Provenance({ provenance, evalRuns, campaignRuns }: Props) {
  return (
    <section className="section">
      <h2>PROVENANCE AND TEST-RUN LEDGER</h2>
      {evalRuns && <Ledger name="Test evaluation" runs={evalRuns} />}
      {campaignRuns && <Ledger name="Fault campaign" runs={campaignRuns} />}
      {provenance && (
        <>
          <h3>Files behind the test evaluation</h3>
          <p className="dim">
            {Object.entries(provenance.versions)
              .map(([k, v]) => `${k} ${v}`)
              .join(", ")}
            . {provenance.cpu}, {provenance.os}.
          </p>
          <div className="scroll">
            <table className="hashes">
              <thead>
                <tr>
                  <th>File</th>
                  <th>SHA-256</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(provenance.files_sha256).map(([file, hash]) => (
                  <tr key={file}>
                    <th scope="row">{file}</th>
                    <td>{hash}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
