from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _get_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens accurately using cl100k_base (fallback to char estimate)."""
    if not text:
        return 0
    try:
        return len(_get_encoder().encode(text))
    except Exception:
        return max(1, len(text) // 4)


def estimate_naive_rag_tokens(query: str, num_files: int) -> int:
    """Estimate tokens a naive full-context RAG call would consume for num_files Excel rows."""
    # Typical naive RAG prompt: ~45 instruction tokens + query + ~16 tokens per retrieved Excel row + ~35 output tokens
    return 45 + count_tokens(query) + (max(1, num_files) * 16) + 35
