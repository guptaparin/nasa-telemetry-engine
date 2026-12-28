"""The append-only log of runs that read test data (design §4.3).

A line is written before anything is scored, so a run that crashes still counts. Lines are never
edited or removed. Evaluations and fault campaigns are counted separately.
"""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from telemetry_engine.data.download import REPO_ROOT

LEDGER_PATH = REPO_ROOT / "results" / "test_runs.jsonl"
KINDS = ("eval", "campaign")


class RerunError(RuntimeError):
    """This kind of run has happened before and no reason was given."""


class DirtyTreeError(RuntimeError):
    """The code or configuration about to be run is not committed."""


class Ledger:
    def __init__(self, path: Path = LEDGER_PATH, repo: Path = REPO_ROOT):
        self.path = Path(path)
        self.repo = Path(repo)

    def _git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(self.repo), *args], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    def runs(self, kind: str | None = None) -> list[dict]:
        if not self.path.is_file():
            return []
        entries = [json.loads(line) for line in self.path.read_text("utf-8").splitlines() if line]
        return [e for e in entries if kind is None or e["kind"] == kind]

    def authorize(
        self, kind: Literal["eval", "campaign"], config_sha: str, reason: str | None
    ) -> dict:
        """Log a run and return its entry, or raise without writing anything."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind of run: {kind}")
        dirty = self._git("status", "--porcelain")
        if dirty:
            raise DirtyTreeError(f"commit everything before a run on test data:\n{dirty}")
        earlier = self.runs(kind)
        reason = (reason or "").strip() or None
        if earlier and reason is None:
            raise RerunError(
                f"{kind} has run {len(earlier)} time(s) already; give a reason with --rerun-reason"
            )
        entry = {
            "kind": kind,
            "run": len(earlier) + 1,
            "commit": self._git("rev-parse", "HEAD"),
            "config_sha256": config_sha,
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "reason": reason,
        }
        self.path.parent.mkdir(exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry) + "\n")
        return entry
