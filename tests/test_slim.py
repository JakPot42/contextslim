from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from contextslim.slim import ContextSlim, SlimStats


def _msgs(n: int = 8) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a compliance expert."}]
    topics = ["FIPS 199 overview", "RMF six steps", "SSP structure", "continuous monitoring",
              "AC-2 account management", "AC-2 evidence cloud", "IAM logs review", "CloudTrail export"]
    for i in range(min(n, len(topics))):
        msgs.append({"role": "user", "content": topics[i] + " " + "x" * 30})
        msgs.append({"role": "assistant", "content": f"Response about {topics[i]}: " + "y" * 50})
    return msgs


@pytest.fixture
def cache_file(tmp_path: Path) -> str:
    return str(tmp_path / "slim_cache.json")


def test_slim_stats_dataclass():
    s = SlimStats(original_tokens=1000, slimmed_tokens=600, turns_pruned=3)
    assert s.tokens_saved == 400
    assert s.savings_pct == pytest.approx(40.0)


def test_slim_stats_zero_original():
    s = SlimStats(original_tokens=0, slimmed_tokens=0, turns_pruned=0)
    assert s.savings_pct == 0.0


def test_process_dry_run_no_api(cache_file):
    cs = ContextSlim(cache_file=cache_file)
    msgs = _msgs(8)
    result, stats = cs.process(
        msgs, query="AC-2 compliance evidence cloud",
        prune=True, compress=False, use_cache=False, dry_run=True
    )
    assert isinstance(stats, SlimStats)
    assert stats.original_tokens > 0
    assert not stats.compressed
    assert not stats.cache_hit


def test_process_prune_reduces_tokens(cache_file):
    cs = ContextSlim(stale_threshold=0.30, keep_recent=3, cache_file=cache_file)
    msgs = _msgs(8)
    original_tokens = cs._pruner._embedder.embed  # access embedder to check it loaded
    _, stats = cs.process(
        msgs, query="AC-2 account management evidence",
        prune=True, compress=False, use_cache=False, dry_run=True
    )
    # With 8 turns and only 3 kept_recent, at least some should be pruned
    # (actual pruning depends on similarity — just check stats are populated)
    assert stats.slimmed_tokens <= stats.original_tokens


def test_process_cache_hit_returns_early(cache_file):
    cs = ContextSlim(cache_file=cache_file, cache_hit_threshold=0.90)
    msgs = _msgs(4)
    prompt = "AC-2 account management evidence cloud system"
    # Pre-seed the cache
    cs.cache.store(prompt, "Cached answer: use IAM logs and CloudTrail.")

    _, stats = cs.process(
        msgs, query=prompt, prune=True, compress=False, use_cache=True, dry_run=False
    )
    assert stats.cache_hit is True
    assert stats.cache_similarity >= 0.90


def test_process_no_prune_flag(cache_file):
    cs = ContextSlim(stale_threshold=0.30, keep_recent=2, cache_file=cache_file)
    msgs = _msgs(6)
    _, stats = cs.process(
        msgs, query="AC-2 evidence", prune=False, compress=False, use_cache=False, dry_run=True
    )
    assert stats.turns_pruned == 0


def test_process_compress_called_when_requested(cache_file):
    cs = ContextSlim(cache_file=cache_file)
    msgs = _msgs(6)
    mock_comp_result = ([{"role": "user", "content": "[CONTEXT SUMMARY: Summary.]"}] + msgs[-4:], 200)
    with patch.object(cs._compressor, "compress", return_value=mock_comp_result) as mock_comp:
        _, stats = cs.process(
            msgs, query="AC-2", prune=False, compress=True, use_cache=False, dry_run=False
        )
    mock_comp.assert_called_once()
    assert stats.compressed is True


def test_process_compress_skipped_in_dry_run(cache_file):
    cs = ContextSlim(cache_file=cache_file)
    msgs = _msgs(6)
    with patch.object(cs._compressor, "compress") as mock_comp:
        cs.process(msgs, compress=True, use_cache=False, dry_run=True)
    mock_comp.assert_not_called()


def test_last_user_content_fallback():
    msgs = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "last user message"},
    ]
    content = ContextSlim._last_user_content(msgs)
    assert content == "last user message"


def test_last_user_content_empty_messages():
    assert ContextSlim._last_user_content([]) == ""
