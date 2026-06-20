from pathlib import Path

import pytest

from contextslim.injector import FileInjector


@pytest.fixture
def file_set(tmp_path: Path) -> dict[str, Path]:
    files = {
        "ac2.md": (
            "# AC-2 Account Management\n\n"
            "Account lifecycle must be documented: create, modify, disable, remove.\n\n"
            "Evidence required: IAM logs, access reviews, CloudTrail events, Config rules."
        ),
        "fips199.md": (
            "# FIPS 199 Security Categorization\n\n"
            "Categorize by Confidentiality, Integrity, Availability.\n\n"
            "Impact levels: LOW, MODERATE, HIGH. High-water mark determines baseline."
        ),
        "readme.md": (
            "# ATO Accelerator\n\n"
            "FastAPI app for NIST 800-53 compliance.\n\n"
            "Generates SSP narratives. DEMO_MODE=True returns pre-baked content."
        ),
    }
    paths = {}
    for name, content in files.items():
        p = tmp_path / name
        p.write_text(content, encoding="utf-8")
        paths[name] = p
    return paths


def test_rank_returns_sorted_descending(file_set):
    fi = FileInjector(top_k=10)
    results = fi.rank("AC-2 account management evidence IAM", list(file_set.values()))
    scores = [score for _, _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_rank_top_k_limits_results(file_set):
    fi = FileInjector(top_k=2)
    results = fi.rank("anything", list(file_set.values()), top_k=2)
    assert len(results) <= 2


def test_rank_relevant_file_first(file_set):
    fi = FileInjector(top_k=3)
    results = fi.rank("AC-2 account lifecycle IAM evidence cloud", list(file_set.values()))
    # ac2.md should rank highest for this query
    top_label = results[0][0]
    assert "ac2" in top_label.lower()


def test_rank_skips_nonexistent_files(tmp_path):
    fi = FileInjector()
    results = fi.rank("anything", [tmp_path / "ghost.md"])
    assert results == []


def test_rank_result_format(file_set):
    fi = FileInjector(top_k=3)
    results = fi.rank("FIPS 199 categorization", list(file_set.values()))
    for label, chunk, score in results:
        assert isinstance(label, str)
        assert isinstance(chunk, str)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0


def test_build_context_block_not_empty(file_set):
    fi = FileInjector(top_k=2)
    block = fi.build_context_block("AC-2 compliance", list(file_set.values()))
    assert "[RELEVANT FILE CONTEXT]" in block
    assert "[END FILE CONTEXT]" in block


def test_build_context_block_empty_on_no_files(tmp_path):
    fi = FileInjector()
    block = fi.build_context_block("anything", [])
    assert block == ""


def test_chunk_large_file(tmp_path):
    large = tmp_path / "large.md"
    paragraphs = [f"Paragraph {i}: " + "x" * 80 for i in range(20)]
    large.write_text("\n\n".join(paragraphs), encoding="utf-8")

    fi = FileInjector(top_k=3)
    results = fi.rank("Paragraph 10 content", [large], top_k=3)
    assert len(results) <= 3
    assert len(results) > 0


def test_labels_include_filename(file_set):
    fi = FileInjector(top_k=5)
    results = fi.rank("anything", list(file_set.values()))
    for label, _, _ in results:
        assert any(name in label for name in file_set)
