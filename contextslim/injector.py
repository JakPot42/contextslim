import re
from pathlib import Path

from contextslim.config import TOP_K_DEFAULT
from contextslim.embedder import Embedder

_MIN_CHUNK_LEN = 30  # ignore chunks shorter than this


class FileInjector:
    """Rank file chunks by relevance to a query and return the top-K.

    Files are split on paragraph boundaries (two or more blank lines),
    then each chunk is embedded and cosine-similarity-ranked against the
    query embedding. Only the top-K chunks are returned, so the injected
    context stays focused.
    """

    def __init__(self, top_k: int = TOP_K_DEFAULT) -> None:
        self.top_k = top_k
        self._embedder = Embedder()

    def _chunk_file(self, path: Path) -> list[tuple[str, str]]:
        """Return (label, text) pairs for each paragraph-level chunk."""
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return []

        raw_chunks = re.split(r"\n{2,}", text)
        result: list[tuple[str, str]] = []
        for i, chunk in enumerate(raw_chunks, start=1):
            chunk = chunk.strip()
            if len(chunk) >= _MIN_CHUNK_LEN:
                result.append((f"{path.name}:chunk{i}", chunk))
        return result

    def rank(
        self,
        query: str,
        file_paths: list[Path | str],
        top_k: int | None = None,
    ) -> list[tuple[str, str, float]]:
        """Return top-K (label, chunk_text, similarity_score) sorted descending.

        Skips files that do not exist or cannot be read.
        """
        k = top_k if top_k is not None else self.top_k
        query_emb = self._embedder.embed(query)

        scored: list[tuple[str, str, float]] = []
        for raw_path in file_paths:
            path = Path(raw_path)
            for label, chunk in self._chunk_file(path):
                chunk_emb = self._embedder.embed(chunk)
                sim = self._embedder.similarity(query_emb, chunk_emb)
                scored.append((label, chunk, sim))

        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[:k]

    def build_context_block(
        self,
        query: str,
        file_paths: list[Path | str],
        top_k: int | None = None,
    ) -> str:
        """Return a formatted context string ready to prepend to a prompt."""
        results = self.rank(query, file_paths, top_k=top_k)
        if not results:
            return ""

        parts = ["[RELEVANT FILE CONTEXT]"]
        for label, chunk, score in results:
            parts.append(f"\n--- {label} (relevance: {score:.2f}) ---\n{chunk}")
        parts.append("\n[END FILE CONTEXT]")
        return "\n".join(parts)
