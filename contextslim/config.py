from pathlib import Path

# Paths
CACHE_DIR = Path.home() / ".contextslim"
CACHE_FILE = CACHE_DIR / "cache.json"

# Model
COMPRESSION_MODEL = "claude-haiku-4-5-20251001"

# Pruner defaults
STALE_THRESHOLD = 0.30   # cosine similarity below this → stale turn
KEEP_RECENT = 3          # always keep last N non-system turns

# Cache defaults
CACHE_HIT_THRESHOLD = 0.92   # cosine similarity above this → cache hit

# Compressor defaults
COMPRESS_KEEP_RECENT = 4     # keep this many recent turns when compressing
MAX_SUMMARY_TOKENS = 200     # Claude Haiku max output for compression

# Injector defaults
TOP_K_DEFAULT = 5            # top-K file chunks to inject

# Embedder
EMBED_DIM = 2048             # hash-space size for bag-of-words embedder

# Token estimation
CHARS_PER_TOKEN = 4.0        # rough English prose estimate (~4 chars/token)
