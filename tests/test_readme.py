"""The README's numbers come from results/ and cannot drift from it (design §10)."""

import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "render_readme_tables", ROOT / "scripts" / "render_readme_tables.py"
)
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_matches_results():
    assert renderer.render(readme()) == readme(), (
        "run: python scripts/render_readme_tables.py"
    )


def test_a_changed_result_changes_the_readme(tmp_path):
    results = shutil.copytree(ROOT / "results", tmp_path / "results")
    path = results / "test_eval.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["variants"]["hybrid_fp32"]["all"]["event_recall"] = 0.001
    path.write_text(json.dumps(data), encoding="utf-8")
    assert renderer.render(readme(), results) != readme()


def test_a_missing_block_is_an_error():
    text = re.sub(r"<!-- BEGIN GENERATED: ablation -->.*?<!-- END GENERATED: ablation -->",
                  "", readme(), flags=re.DOTALL)
    with pytest.raises(ValueError, match="ablation"):
        renderer.render(text)


def test_no_metric_is_typed_outside_the_generated_blocks():
    prose = re.sub(r"https?://\S+", "", renderer.BLOCK.sub("", readme()))
    assert re.findall(r"\d+\.\d{3}|\d{1,3}(?:,\d{3})+", prose) == []


def test_run_count_is_the_ledger_length():
    lines = (ROOT / "results" / "test_runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert f"**{len(lines)} logged test runs**" in readme()


def test_linked_local_files_exist():
    links = re.findall(r"\]\((?!https?:|#)([^)#]+)", readme())
    assert any(link.startswith("docs/media/") for link in links)
    assert [link for link in links if not (ROOT / link).is_file()] == []
