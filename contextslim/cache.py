import json
import time
from pathlib import Path

import numpy as np

from contextslim.config import CACHE_FILE, CACHE_HIT_THRESHOLD
from contextslim.embedder import Embedder


class SemanticCache:
    """Persistent semantic-similarity cache for prompt/response pairs.

    Embeddings are stored as JSON lists so no numpy binary format is needed.
    On lookup, the incoming prompt is embedded and compared against all
    cached embeddings via cosine similarity. If the best match exceeds
    ``hit_threshold``, the cached response is returned and no API call is made.
    """

    def __init__(
        self,
        cache_file: Path | str = CACHE_FILE,
        hit_threshold: float = CACHE_HIT_THRESHOLD,
    ) -> None:
        self._path = Path(cache_file)
        self.hit_threshold = hit_threshold
        self._embedder = Embedder()
        self._entries: list[dict] = []
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._entries = [
                {**e, "embedding": np.array(e["embedding"], dtype=np.float32)}
                for e in raw
            ]
        except (json.JSONDecodeError, KeyError):
            self._entries = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = [
            {**{k: v for k, v in e.items() if k != "embedding"}, "embedding": e["embedding"].tolist()}
            for e in self._entries
        ]
        self._path.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")

    # ── public API ────────────────────────────────────────────────────────────

    def lookup(self, prompt: str) -> tuple[str | None, float]:
        """Return (cached_response, similarity) or (None, 0.0) on miss."""
        if not self._entries:
            return None, 0.0

        emb = self._embedder.embed(prompt)
        best_sim = 0.0
        best_resp: str | None = None

        for entry in self._entries:
            sim = self._embedder.similarity(emb, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_resp = entry["response"]

        if best_sim >= self.hit_threshold:
            return best_resp, best_sim
        return None, best_sim

    def store(self, prompt: str, response: str) -> None:
        """Cache a (prompt, response) pair."""
        emb = self._embedder.embed(prompt)
        self._entries.append(
            {
                "embedding": emb,
                "prompt_preview": prompt[:300],
                "response": response,
                "timestamp": time.time(),
            }
        )
        self._save()

    def clear(self) -> int:
        """Delete all cached entries. Returns the number removed."""
        n = len(self._entries)
        self._entries = []
        if self._path.exists():
            self._path.unlink()
        return n

    def stats(self) -> dict:
        size = self._path.stat().st_size if self._path.exists() else 0
        return {
            "entries": len(self._entries),
            "cache_file": str(self._path),
            "size_bytes": size,
        }
