import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from main import cli


@pytest.fixture
def runner():
    return CliRunner()


def _convo(n: int = 8) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a compliance expert."}]
    for i in range(n):
        msgs.append({"role": "user", "content": f"Question about FIPS 199 topic {i}: " + "x" * 30})
        msgs.append({"role": "assistant", "content": f"Answer {i}: " + "y" * 50})
    return msgs


def test_slim_dry_run(runner, tmp_path):
    convo_file = tmp_path / "convo.json"
    convo_file.write_text(json.dumps(_convo(6)), encoding="utf-8")

    result = runner.invoke(cli, [
        "slim", str(convo_file),
        "--query", "AC-2 evidence",
        "--dry-run",
        "--no-cache",
    ])
    assert result.exit_code == 0
    assert "Original" in result.output
    assert "After slim" in result.output
    assert "Dry-run" in result.output


def test_slim_outputs_valid_json(runner, tmp_path):
    convo_file = tmp_path / "convo.json"
    convo_file.write_text(json.dumps(_convo(4)), encoding="utf-8")
    out_file = tmp_path / "out.json"

    result = runner.invoke(cli, [
        "slim", str(convo_file),
        "--no-cache",
        "--output", str(out_file),
    ])
    assert result.exit_code == 0
    data = json.loads(out_file.read_text())
    assert isinstance(data, list)
    assert all("role" in m for m in data)


def test_slim_invalid_json_errors(runner, tmp_path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("not json", encoding="utf-8")
    result = runner.invoke(cli, ["slim", str(bad_file), "--no-cache"])
    assert result.exit_code != 0


def test_slim_non_array_json_errors(runner, tmp_path):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"role": "user"}', encoding="utf-8")
    result = runner.invoke(cli, ["slim", str(bad_file), "--no-cache"])
    assert result.exit_code != 0


def test_cache_stats_command(runner, tmp_path):
    with patch("main.SemanticCache") as mock_cls:
        mock_inst = MagicMock()
        mock_inst.stats.return_value = {
            "entries": 5,
            "cache_file": str(tmp_path / "cache.json"),
            "size_bytes": 1024,
        }
        mock_cls.return_value = mock_inst
        result = runner.invoke(cli, ["cache", "stats"])
    assert result.exit_code == 0
    assert "5" in result.output


def test_inject_ranks_files(runner, tmp_path):
    f1 = tmp_path / "ac2.md"
    f2 = tmp_path / "other.md"
    f1.write_text(
        "# AC-2 Account Management\n\nAccount lifecycle IAM evidence required.\n\nCloudTrail logs.",
        encoding="utf-8",
    )
    f2.write_text(
        "# FIPS 199\n\nCategorization by CIA triad.\n\nLOW MODERATE HIGH baselines.",
        encoding="utf-8",
    )
    result = runner.invoke(cli, [
        "inject",
        "--query", "AC-2 account management evidence IAM",
        str(f1), str(f2),
        "--top-k", "2",
    ])
    assert result.exit_code == 0
    assert "ac2" in result.output.lower()


def test_inject_context_block_flag(runner, tmp_path):
    f = tmp_path / "controls.md"
    f.write_text("# Controls\n\nAC-2 governs account lifecycle management.\n\nEvidence required.", encoding="utf-8")
    result = runner.invoke(cli, [
        "inject",
        "--query", "account management",
        str(f),
        "--context-block",
    ])
    assert result.exit_code == 0
    assert "[RELEVANT FILE CONTEXT]" in result.output


def test_inject_no_files_found(runner, tmp_path):
    result = runner.invoke(cli, [
        "inject",
        "--query", "anything",
        str(tmp_path / "nonexistent.md"),
    ])
    assert result.exit_code == 0
    assert "No chunks" in result.output


def test_demo_runs_without_api_key(runner):
    result = runner.invoke(cli, ["demo"])
    assert result.exit_code == 0
    assert "Feature 1" in result.output
    assert "Feature 2" in result.output
    assert "Feature 3" in result.output
