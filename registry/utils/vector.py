"""Vector math helpers shared across the registry.

Cosine similarity is used by the DocumentDB hybrid search re-ranker
(``SearchRepository``). Kept here so any future caller imports from a
single canonical implementation.
"""

import math


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length float vectors.

    Returns 0.0 for any of: empty vectors, length mismatch, or a vector
    with zero magnitude. Otherwise, returns a value in ``[-1.0, 1.0]``;
    in practice both inputs are non-negative-ish (sentence-transformer
    or LiteLLM embeddings) and results land in roughly ``[0.0, 1.0]``.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    # sumprod runs in C. Client-side search calls this once per indexed tool, so a
    # Python loop here would dominate the time a search takes.
    dot = math.sumprod(a, b)
    norm_a = math.sqrt(math.sumprod(a, a))
    norm_b = math.sqrt(math.sumprod(b, b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
