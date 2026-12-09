"""Token counting with a persistent cache per (tokenizer, text hash) (manual 16.7)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..util import sha256_text


class TokenCounter:
    def __init__(self, cache_path: str | Path, tokenizer: str = "tiktoken:o200k_base"):
        self.tokenizer_name = tokenizer
        kind, _, name = tokenizer.partition(":")
        if kind == "tiktoken":
            import tiktoken

            self._enc = tiktoken.get_encoding(name)
            self._count = lambda t: len(self._enc.encode(t, disallowed_special=()))
        elif kind == "chars4":  # crude offline fallback for tests: ~4 chars per token
            self._enc = None
            self._count = lambda t: max(1, (len(t) + 3) // 4)
        else:
            raise ValueError(f"unknown tokenizer {tokenizer}")
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(cache_path, isolation_level=None)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute(
            "CREATE TABLE IF NOT EXISTS tokens (tokenizer TEXT, text_sha256 TEXT, n INTEGER, PRIMARY KEY(tokenizer, text_sha256))"
        )
        self.hits = 0
        self.misses = 0

    def count(self, text: str) -> int:
        h = sha256_text(text)
        row = self.con.execute(
            "SELECT n FROM tokens WHERE tokenizer=? AND text_sha256=?", (self.tokenizer_name, h)
        ).fetchone()
        if row:
            self.hits += 1
            return row[0]
        self.misses += 1
        n = self._count(text)
        self.con.execute("INSERT OR REPLACE INTO tokens VALUES (?,?,?)", (self.tokenizer_name, h, n))
        return n

    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate to at most max_tokens tokens (identically for every system)."""
        if self._enc is None:
            return text[: max_tokens * 4]
        toks = self._enc.encode(text, disallowed_special=())
        if len(toks) <= max_tokens:
            return text
        return self._enc.decode(toks[:max_tokens])

    def close(self):
        self.con.close()
