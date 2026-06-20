import anthropic

from contextslim.config import COMPRESS_KEEP_RECENT, COMPRESSION_MODEL, MAX_SUMMARY_TOKENS
from contextslim.token_counter import count_messages, estimate_tokens

_COMPRESS_PROMPT = (
    "Compress this conversation history into a 2-3 sentence factual summary. "
    "Preserve: decisions made, key facts established, current task context. "
    "Omit: pleasantries, repeated explanations, superseded attempts. "
    "Output only the summary — no preamble, no labels."
)


class Compressor:
    """Compress old conversation history into a compact summary via Claude Haiku.

    The oldest turns (beyond keep_recent) are summarised into a single
    [CONTEXT SUMMARY: ...] user message. The most recent turns are preserved
    verbatim so Claude retains the immediate conversation thread.
    """

    def __init__(
        self,
        model: str = COMPRESSION_MODEL,
        keep_recent: int = COMPRESS_KEEP_RECENT,
    ) -> None:
        self.model = model
        self.keep_recent = keep_recent

    def compress(self, messages: list[dict]) -> tuple[list[dict], int]:
        """Return (compressed_messages, tokens_saved).

        If there are too few non-system turns to compress, returns the
        original list unchanged with tokens_saved=0.
        """
        system = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        if len(non_system) <= self.keep_recent:
            return list(messages), 0

        to_compress = non_system[: -self.keep_recent]
        recent = non_system[-self.keep_recent :]

        history_text = "\n".join(
            f"{m['role'].upper()}: {m.get('content', '')}" for m in to_compress
        )
        original_tokens = estimate_tokens(history_text)

        client = anthropic.Anthropic()
        try:
            resp = client.messages.create(
                model=self.model,
                max_tokens=MAX_SUMMARY_TOKENS,
                messages=[{"role": "user", "content": f"{_COMPRESS_PROMPT}\n\n{history_text}"}],
            )
            summary = resp.content[0].text.strip()
        except Exception as exc:
            raise RuntimeError(f"Compression API error: {exc}") from exc

        summary_msg = {"role": "user", "content": f"[CONTEXT SUMMARY: {summary}]"}
        compressed_tokens = estimate_tokens(summary)
        tokens_saved = max(0, original_tokens - compressed_tokens)

        return system + [summary_msg] + recent, tokens_saved
