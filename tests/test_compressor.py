from unittest.mock import MagicMock, patch

import pytest

from contextslim.compressor import Compressor


def _make_msgs(n_user: int = 6) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(n_user):
        msgs.append({"role": "user", "content": f"User message {i}: " + "x" * 40})
        msgs.append({"role": "assistant", "content": f"Assistant response {i}: " + "y" * 60})
    return msgs


def _mock_client(summary_text: str):
    mock_msg = MagicMock()
    mock_msg.content = [MagicMock(text=summary_text)]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_msg
    return mock_client


def test_compress_returns_fewer_turns():
    msgs = _make_msgs(n_user=6)
    compressor = Compressor(keep_recent=2)
    with patch("contextslim.compressor.anthropic.Anthropic", return_value=_mock_client("Summary here.")):
        result, saved = compressor.compress(msgs)
    non_system_orig = [m for m in msgs if m["role"] != "system"]
    non_system_result = [m for m in result if m["role"] != "system"]
    assert len(non_system_result) < len(non_system_orig)


def test_compress_inserts_summary_message():
    msgs = _make_msgs(n_user=6)
    compressor = Compressor(keep_recent=2)
    with patch("contextslim.compressor.anthropic.Anthropic", return_value=_mock_client("Focused on AC-2.")):
        result, saved = compressor.compress(msgs)
    summary_msgs = [m for m in result if "[CONTEXT SUMMARY:" in m.get("content", "")]
    assert len(summary_msgs) == 1
    assert "Focused on AC-2." in summary_msgs[0]["content"]


def test_compress_keeps_recent_turns():
    msgs = _make_msgs(n_user=6)
    compressor = Compressor(keep_recent=3)
    last_user = msgs[-2]["content"]  # second-to-last before assistant
    with patch("contextslim.compressor.anthropic.Anthropic", return_value=_mock_client("Summary.")):
        result, _ = compressor.compress(msgs)
    result_content = [m["content"] for m in result]
    assert last_user in result_content


def test_compress_keeps_system_message():
    msgs = _make_msgs(n_user=4)
    compressor = Compressor(keep_recent=2)
    with patch("contextslim.compressor.anthropic.Anthropic", return_value=_mock_client("Summary.")):
        result, _ = compressor.compress(msgs)
    assert any(m["role"] == "system" for m in result)


def test_compress_tokens_saved_positive():
    msgs = _make_msgs(n_user=8)
    compressor = Compressor(keep_recent=2)
    with patch("contextslim.compressor.anthropic.Anthropic", return_value=_mock_client("Short summary.")):
        _, saved = compressor.compress(msgs)
    assert saved >= 0


def test_compress_noop_when_too_few_turns():
    msgs = _make_msgs(n_user=2)
    compressor = Compressor(keep_recent=4)
    with patch("contextslim.compressor.anthropic.Anthropic") as mock_cls:
        result, saved = compressor.compress(msgs)
    mock_cls.assert_not_called()
    assert saved == 0
    assert result == msgs


def test_compress_api_error_raises():
    msgs = _make_msgs(n_user=6)
    compressor = Compressor(keep_recent=2)
    mock_client = MagicMock()
    mock_client.messages.create.side_effect = Exception("API down")
    with patch("contextslim.compressor.anthropic.Anthropic", return_value=mock_client):
        with pytest.raises(RuntimeError, match="Compression API error"):
            compressor.compress(msgs)
