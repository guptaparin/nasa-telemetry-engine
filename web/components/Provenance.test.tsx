import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Provenance } from "@/components/Provenance";
import { campaign, provenance, testEval } from "@/test/fixtures";

describe("Provenance", () => {
  it("shows the hashes, the test-run counts and every reason", () => {
    const { container } = render(
      <Provenance provenance={provenance()} evalRuns={testEval().test_runs} campaignRuns={campaign().test_runs} />,
    );
    for (const text of [
      "deadbeef",
      "artifacts/fake.onnx",
      "Test evaluation: 2 runs",
      "Fault campaign: 1 run",
      "a stated reason",
      "first run",
      "9.9.9",
    ]) {
      expect(container.textContent).toContain(text);
    }
  });
});
