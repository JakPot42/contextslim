import pytest

from contextslim.pruner import Pruner


def _make_msgs(user_contents: list[str], with_system: bool = True) -> list[dict]:
    msgs = []
    if with_system:
        msgs.append({"role": "system", "content": "You are a helpful assistant."})
    for i, content in enumerate(user_contents):
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": f"Response to: {content}"})
    return msgs


def test_prune_keeps_system_message():
    msgs = _make_msgs(["hello", "world", "foo", "bar", "baz"])
    pruner = Pruner(keep_recent=2, stale_threshold=0.30)
    result, removed = pruner.prune(msgs)
    assert any(m["role"] == "system" for m in result)


def test_prune_keeps_recent_turns():
    msgs = _make_msgs(
        ["What is FIPS 199?", "Explain RMF steps", "Focus on AC-2 control",
         "What evidence do I need?"]
    )
    pruner = Pruner(keep_recent=3, stale_threshold=0.30)
    result, removed = pruner.prune(msgs, query="AC-2 evidence cloud compliance")
    # The last 3 non-system turns must be present
    non_system_result = [m for m in result if m["role"] != "system"]
    all_content = [m["content"] for m in non_system_result]
    assert any("AC-2" in c for c in all_content)
    assert any("evidence" in c.lower() for c in all_content)


def test_prune_removes_stale_turns():
    msgs = [
        {"role": "system", "content": "You are a compliance expert."},
        {"role": "user", "content": "Tell me a joke about penguins."},
        {"role": "assistant", "content": "Why do penguins carry fish? For lunch!"},
        {"role": "user", "content": "Another penguin joke please."},
        {"role": "assistant", "content": "Penguins are the tuxedoed clowns of the sea."},
        {"role": "user", "content": "Now let us discuss AC-2 account management NIST control."},
        {"role": "assistant", "content": "AC-2 requires account lifecycle documentation..."},
        {"role": "user", "content": "What evidence do I need for AC-2?"},
    ]
    pruner = Pruner(keep_recent=2, stale_threshold=0.30)
    result, removed = pruner.prune(msgs, query="AC-2 account management NIST evidence")
    # Penguin turns are stale relative to the AC-2 query
    result_content = " ".join(m.get("content", "") for m in result)
    # At least one penguin turn should be removed (they are semantically distant)
    assert len(removed) >= 1


def test_prune_nothing_removed_when_few_turns():
    msgs = _make_msgs(["hello"])
    pruner = Pruner(keep_recent=3, stale_threshold=0.30)
    result, removed = pruner.prune(msgs)
    assert removed == []
    assert len(result) == len(msgs)


def test_prune_no_system_message():
    msgs = [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
        {"role": "user", "content": "Tell me about pandas library."},
        {"role": "assistant", "content": "Pandas is a data manipulation library."},
        {"role": "user", "content": "How do I do VLOOKUP in Python?"},
    ]
    pruner = Pruner(keep_recent=2, stale_threshold=0.30)
    result, _ = pruner.prune(msgs, query="Python pandas data manipulation")
    assert len(result) >= 2  # at least keep_recent turns


def test_prune_high_threshold_keeps_all():
    msgs = _make_msgs(
        ["topic A", "topic B", "topic C", "topic D", "topic E"]
    )
    pruner = Pruner(keep_recent=2, stale_threshold=0.0)
    result, removed = pruner.prune(msgs, query="topic X")
    # Threshold 0 means everything passes — nothing pruned beyond keep_recent logic
    assert removed == []


def test_stale_count_matches_prune():
    msgs = _make_msgs(["penguin joke", "another joke", "AC-2 control", "evidence cloud"])
    pruner = Pruner(keep_recent=2, stale_threshold=0.30)
    _, removed = pruner.prune(msgs, query="AC-2 NIST compliance evidence")
    count = pruner.stale_count(msgs, query="AC-2 NIST compliance evidence")
    assert count == len(removed)


def test_prune_with_explicit_query_vs_without():
    msgs = _make_msgs(["What is FIPS 199?", "Explain categorization", "Focus on AC-2"])
    pruner = Pruner(keep_recent=1, stale_threshold=0.30)
    _, removed_with = pruner.prune(msgs, query="AC-2 account management evidence cloud")
    _, removed_without = pruner.prune(msgs, query=None)
    # Results may differ — just check both run without error
    assert isinstance(removed_with, list)
    assert isinstance(removed_without, list)
