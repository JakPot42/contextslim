from dataclasses import dataclass, field

from contextslim.cache import SemanticCache
from contextslim.compressor import Compressor
from contextslim.config import (
    CACHE_HIT_THRESHOLD,
    COMPRESS_KEEP_RECENT,
    COMPRESSION_MODEL,
    KEEP_RECENT,
    STALE_THRESHOLD,
)
from contextslim.pruner import Pruner
from contextslim.token_counter import count_messages


@dataclass
class SlimStats:
    original_tokens: int
    slimmed_tokens: int
    turns_pruned: int
    pruned_indices: list[int] = field(default_factory=list)
    compressed: bool = False
    compression_tokens_saved: int = 0
    cache_hit: bool = False
    cache_similarity: float = 0.0

    @property
    def tokens_saved(self) -> int:
        return max(0, self.original_tokens - self.slimmed_tokens)

    @property
    def savings_pct(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return 100.0 * self.tokens_saved / self.original_tokens


class ContextSlim:
    """Orchestrate pruning, compression, and cache lookup for a message list.

    Usage::

        slim = ContextSlim()
        messages, stats = slim.process(messages, query="fix the auth bug")
        print(f"Saved {stats.savings_pct:.1f}% of tokens")
    """

    def __init__(
        self,
        keep_recent: int = KEEP_RECENT,
        stale_threshold: float = STALE_THRESHOLD,
        compression_model: str = COMPRESSION_MODEL,
        compress_keep_recent: int = COMPRESS_KEEP_RECENT,
        cache_hit_threshold: float = CACHE_HIT_THRESHOLD,
        cache_file: str | None = None,
    ) -> None:
        kwargs = {} if cache_file is None else {"cache_file": cache_file}
        self._pruner = Pruner(keep_recent=keep_recent, stale_threshold=stale_threshold)
        self._compressor = Compressor(model=compression_model, keep_recent=compress_keep_recent)
        self._cache = SemanticCache(hit_threshold=cache_hit_threshold, **kwargs)

    @property
    def cache(self) -> SemanticCache:
        return self._cache

    def process(
        self,
        messages: list[dict],
        *,
        query: str | None = None,
        prune: bool = True,
        compress: bool = False,
        use_cache: bool = True,
        dry_run: bool = False,
    ) -> tuple[list[dict], SlimStats]:
        """Process a message list and return (optimised_messages, stats).

        Args:
            messages:   Standard Claude message list (role/content dicts).
            query:      The current user query. Used as the similarity
                        reference for pruning. Falls back to the last user
                        message if not provided.
            prune:      Remove stale turns below the similarity threshold.
            compress:   Summarise old history via Claude Haiku.
                        Ignored when dry_run=True (requires an API call).
            use_cache:  Check the semantic cache before processing.
                        On a hit, returns immediately without pruning/compressing.
            dry_run:    Analyse only — prune runs (no API call), compress is
                        skipped. Returns token savings statistics without
                        mutating the cache.
        """
        original_tokens = count_messages(messages)
        stats = SlimStats(
            original_tokens=original_tokens,
            slimmed_tokens=original_tokens,
            turns_pruned=0,
        )

        # ── cache lookup ────────────────────────────────────────────────────
        if use_cache and not dry_run:
            prompt = query or self._last_user_content(messages)
            cached_response, sim = self._cache.lookup(prompt)
            if cached_response is not None:
                stats.cache_hit = True
                stats.cache_similarity = sim
                stats.slimmed_tokens = original_tokens
                return list(messages), stats
            stats.cache_similarity = sim

        # ── prune ───────────────────────────────────────────────────────────
        working = list(messages)
        if prune:
            working, removed = self._pruner.prune(working, query=query)
            stats.turns_pruned = len(removed)
            stats.pruned_indices = removed

        # ── compress (skipped in dry-run — needs an API call) ───────────────
        if compress and not dry_run:
            working, comp_saved = self._compressor.compress(working)
            stats.compressed = True
            stats.compression_tokens_saved = comp_saved

        stats.slimmed_tokens = count_messages(working)
        return working, stats

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _last_user_content(messages: list[dict]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg.get("content", "")
        return ""
