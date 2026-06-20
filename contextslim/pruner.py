from contextslim.config import KEEP_RECENT, STALE_THRESHOLD
from contextslim.embedder import Embedder


class Pruner:
    """Remove conversation turns whose content is no longer relevant to the current task.

    Strategy:
    - System messages are never touched.
    - The most recent ``keep_recent`` non-system turns are always kept.
    - Older turns are compared against the reference text (the latest user
      message or an explicit query). Turns with cosine similarity below
      ``stale_threshold`` are dropped.
    """

    def __init__(
        self,
        keep_recent: int = KEEP_RECENT,
        stale_threshold: float = STALE_THRESHOLD,
    ) -> None:
        self.keep_recent = keep_recent
        self.stale_threshold = stale_threshold
        self._embedder = Embedder()

    def prune(
        self,
        messages: list[dict],
        query: str | None = None,
    ) -> tuple[list[dict], list[int]]:
        """Return (pruned_messages, indices_of_removed_turns).

        ``indices_of_removed_turns`` are positions in the original list.
        """
        system = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        if len(non_system) <= self.keep_recent:
            return list(messages), []

        recent = non_system[-self.keep_recent :]
        older = non_system[: -self.keep_recent]

        reference = query or (recent[-1].get("content", "") if recent else "")
        ref_emb = self._embedder.embed(reference)

        kept: list[dict] = []
        removed_indices: list[int] = []
        system_count = len(system)

        for i, msg in enumerate(older):
            emb = self._embedder.embed(msg.get("content", ""))
            sim = self._embedder.similarity(ref_emb, emb)
            if sim >= self.stale_threshold:
                kept.append(msg)
            else:
                removed_indices.append(system_count + i)

        return system + kept + recent, removed_indices

    def stale_count(self, messages: list[dict], query: str | None = None) -> int:
        """Return how many turns would be pruned without modifying anything."""
        _, removed = self.prune(messages, query)
        return len(removed)
