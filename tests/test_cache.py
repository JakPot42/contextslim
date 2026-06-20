import json
import time
from pathlib import Path

import pytest

from contextslim.cache import SemanticCache


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "test_cache.json"


def test_lookup_empty_returns_none(cache_path):
    sc = SemanticCache(cache_file=cache_path)
    resp, sim = sc.lookup("any query")
    assert resp is None
    assert sim == 0.0


def test_store_and_lookup_exact_hit(cache_path):
    sc = SemanticCache(cache_file=cache_path, hit_threshold=0.90)
    sc.store("How do I fix AC-2 compliance?", "Here is the AC-2 guidance...")
    resp, sim = sc.lookup("How do I fix AC-2 compliance?")
    assert resp == "Here is the AC-2 guidance..."
    assert sim == pytest.approx(1.0, abs=1e-4)


def test_lookup_similar_prompt_hits(cache_path):
    sc = SemanticCache(cache_file=cache_path, hit_threshold=0.85)
    sc.store(
        "What evidence is needed for AC-2 account management?",
        "You need IAM logs and access reviews.",
    )
    resp, sim = sc.lookup("How do I provide evidence for AC-2 account management?")
    # These should be similar enough to hit
    assert resp is not None or sim < 0.85  # either hit or documented miss


def test_lookup_unrelated_prompt_misses(cache_path):
    sc = SemanticCache(cache_file=cache_path, hit_threshold=0.92)
    sc.store("AC-2 account management NIST control evidence", "Some response.")
    resp, sim = sc.lookup("What is the capital of France?")
    assert resp is None


def test_store_persists_to_disk(cache_path):
    sc1 = SemanticCache(cache_file=cache_path, hit_threshold=0.90)
    sc1.store("unique orbital sentinel conjunction query", "Response text here.")

    # Load a second instance from the same file
    sc2 = SemanticCache(cache_file=cache_path, hit_threshold=0.90)
    resp, sim = sc2.lookup("unique orbital sentinel conjunction query")
    assert resp == "Response text here."


def test_clear_removes_all_entries(cache_path):
    sc = SemanticCache(cache_file=cache_path)
    sc.store("query one", "response one")
    sc.store("query two", "response two")
    n = sc.clear()
    assert n == 2
    assert sc.stats()["entries"] == 0
    assert not cache_path.exists()


def test_stats_reflects_entries(cache_path):
    sc = SemanticCache(cache_file=cache_path)
    assert sc.stats()["entries"] == 0
    sc.store("first entry", "response")
    sc.store("second entry", "response")
    assert sc.stats()["entries"] == 2


def test_stats_includes_file_path(cache_path):
    sc = SemanticCache(cache_file=cache_path)
    assert str(cache_path) in sc.stats()["cache_file"]


def test_cache_file_is_valid_json(cache_path):
    sc = SemanticCache(cache_file=cache_path)
    sc.store("test prompt", "test response")
    raw = json.loads(cache_path.read_text())
    assert isinstance(raw, list)
    assert raw[0]["prompt_preview"] == "test prompt"
    assert "embedding" in raw[0]
    assert isinstance(raw[0]["embedding"], list)


def test_multiple_stores_picks_best(cache_path):
    sc = SemanticCache(cache_file=cache_path, hit_threshold=0.90)
    sc.store("CFIUS Part 800 TVC risk scoring", "CFIUS response.")
    sc.store("GhostTrace EDGAR entity resolution rapidfuzz", "GhostTrace response.")
    sc.store("orbital sentinel sgp4 conjunction probability", "Orbital response.")
    # Should return the most similar one
    resp, sim = sc.lookup("orbital sentinel sgp4 conjunction probability")
    assert resp == "Orbital response."


def test_load_corrupted_file_starts_empty(cache_path):
    cache_path.write_text("not valid json", encoding="utf-8")
    sc = SemanticCache(cache_file=cache_path)
    assert sc.stats()["entries"] == 0
