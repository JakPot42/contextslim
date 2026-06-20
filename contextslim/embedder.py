import re

import numpy as np

from contextslim.config import EMBED_DIM


class Embedder:
    """Hash-based bag-of-words embedder with L2 normalization.

    Uses a fixed-size hash space — no vocabulary to build, no downloads.
    Identical to the GhostTrace ChromaDB pattern: lexical not semantic,
    but effective for catching near-duplicate prompts and relevance ranking
    over technical prose. A neural model is a one-function swap.
    """

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b[a-z][a-z0-9]*\b", text.lower())

    def embed(self, text: str) -> np.ndarray:
        """Return an L2-normalized float32 vector."""
        tokens = self._tokenize(text)
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in tokens:
            vec[hash(token) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0.0 else vec

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two L2-normalized vectors."""
        return float(np.dot(a, b))
