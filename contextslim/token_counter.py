from contextslim.config import CHARS_PER_TOKEN

_ROLE_OVERHEAD = 4  # tokens for role + formatting per message


def estimate_tokens(text: str) -> int:
    """Estimate token count at ~4 chars/token (good approximation for English)."""
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def count_messages(messages: list[dict]) -> int:
    """Estimate total tokens across a list of Claude-format messages."""
    return sum(estimate_tokens(m.get("content", "")) + _ROLE_OVERHEAD for m in messages)
