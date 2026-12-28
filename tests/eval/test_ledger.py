import json
import subprocess

import pytest

from telemetry_engine.eval.ledger import DirtyTreeError, Ledger, RerunError


def git(repo, *args):
    base = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(base + list(args), check=True, capture_output=True)


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "--allow-empty", "-m", "c")


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    commit(tmp_path)
    return tmp_path


@pytest.fixture
def ledger(repo):
    return Ledger(repo / "results" / "test_runs.jsonl", repo=repo)


def test_first_run_is_logged_with_commit_config_and_time(repo, ledger):
    entry = ledger.authorize("eval", "abc", None)
    lines = ledger.path.read_text("utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [entry]
    assert entry["kind"] == "eval" and entry["config_sha256"] == "abc" and entry["run"] == 1
    assert len(entry["commit"]) == 40 and entry["time"].endswith("+00:00")
    assert entry["reason"] is None


def test_a_dirty_tree_is_refused(repo, ledger):
    (repo / "code.py").write_text("x = 2\n")
    with pytest.raises(DirtyTreeError):
        ledger.authorize("eval", "abc", None)
    assert not ledger.path.exists()


def test_an_untracked_file_is_dirty_too(repo, ledger):
    (repo / "new.py").write_text("")
    with pytest.raises(DirtyTreeError):
        ledger.authorize("eval", "abc", None)


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_a_second_run_without_a_reason_is_refused(repo, ledger, reason):
    ledger.authorize("eval", "abc", None)
    commit(repo)
    before = ledger.path.read_bytes()
    with pytest.raises(RerunError):
        ledger.authorize("eval", "abc", reason)
    assert ledger.path.read_bytes() == before


def test_a_second_run_with_a_reason_appends_and_keeps_line_one(repo, ledger):
    ledger.authorize("eval", "abc", None)
    commit(repo)
    first = ledger.path.read_bytes()
    entry = ledger.authorize("eval", "def", "fixed a crash")
    after = ledger.path.read_bytes()
    assert after.startswith(first) and after.count(b"\n") == 2
    assert entry["run"] == 2 and entry["reason"] == "fixed a crash"


def test_reruns_are_counted_per_kind(repo, ledger):
    ledger.authorize("eval", "abc", None)
    commit(repo)
    assert ledger.authorize("campaign", "abc", None)["run"] == 1
    assert len(ledger.runs("eval")) == 1 and len(ledger.runs()) == 2


def test_an_unknown_kind_is_refused(ledger):
    with pytest.raises(ValueError):
        ledger.authorize("peek", "abc", None)
