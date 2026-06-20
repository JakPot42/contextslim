from contextslim.token_counter import count_messages, estimate_tokens


def test_estimate_tokens_basic():
    # 40 chars / 4 = 10 tokens
    assert estimate_tokens("a" * 40) == 10


def test_estimate_tokens_minimum_one():
    assert estimate_tokens("") == 1
    assert estimate_tokens("hi") == 1


def test_estimate_tokens_scales_with_length():
    short = estimate_tokens("short text")
    long = estimate_tokens("short text " * 20)
    assert long > short


def test_count_messages_empty():
    assert count_messages([]) == 0


def test_count_messages_single():
    msgs = [{"role": "user", "content": "a" * 400}]
    tokens = count_messages(msgs)
    assert tokens == 100 + 4  # 400/4 + role overhead


def test_count_messages_multiple():
    msgs = [
        {"role": "system", "content": "a" * 80},
        {"role": "user", "content": "b" * 40},
        {"role": "assistant", "content": "c" * 160},
    ]
    tokens = count_messages(msgs)
    expected = (80 // 4 + 4) + (40 // 4 + 4) + (160 // 4 + 4)
    assert tokens == expected


def test_count_messages_missing_content():
    msgs = [{"role": "user"}]
    assert count_messages(msgs) >= 1
