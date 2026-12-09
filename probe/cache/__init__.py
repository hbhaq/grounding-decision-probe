"""Response cache (manual 16): an index over the write-once raw archive.

A cache key is the request hash plus a replicate tag, so main, latency and each
consistency run never share answers. Warm-up and smoke jobs carry no tag and are
never looked up. Smoke answers are written to the `debug` namespace only, so they
can never feed a results run. Entries are never deleted: invalidation marks them.
The runner re-checks every hit (archive hash, endpoint, model, current parser)
before reusing it.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..util import iso_ms, sha256_text

RESULTS_NS = "results"
DEBUG_NS = "debug"

_COLS = ("request_sha256", "replicate_tag", "system", "model_id_returned", "api_version", "endpoint_base",
         "origin_run_id", "origin_attempt_id", "raw_path", "raw_sha256", "response_sha256", "t_received",
         "latency_ms", "input_tokens", "output_tokens", "cached_tokens", "cost_usd", "parser_version_at_write", "valid")


def cache_key(request_sha256: str, replicate_tag: str | None) -> str | None:
    """None when the job must always be sent live (warm-up, smoke)."""
    if replicate_tag is None:
        return None
    return sha256_text(f"{request_sha256}|{replicate_tag}")


class ResponseCache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=FULL")
        self.con.executescript(
            """
            CREATE TABLE IF NOT EXISTS responses (
              namespace TEXT NOT NULL, cache_key TEXT NOT NULL,
              request_sha256 TEXT, replicate_tag TEXT, system TEXT, model_id_returned TEXT, api_version TEXT,
              endpoint_base TEXT, origin_run_id TEXT, origin_attempt_id TEXT, raw_path TEXT, raw_sha256 TEXT,
              response_sha256 TEXT, t_received TEXT, latency_ms REAL, input_tokens INTEGER, output_tokens INTEGER,
              cached_tokens INTEGER, cost_usd REAL, parser_version_at_write TEXT, valid INTEGER,
              invalidated_at TEXT, invalidated_reason TEXT, created_at TEXT,
              PRIMARY KEY (namespace, cache_key)
            );
            CREATE INDEX IF NOT EXISTS responses_system ON responses(system, t_received);
            """
        )

    def close(self):
        self.con.close()

    def get(self, key: str | None, namespace: str = RESULTS_NS):
        if key is None:
            return None
        return self.con.execute(
            "SELECT * FROM responses WHERE namespace=? AND cache_key=? AND invalidated_at IS NULL AND valid=1",
            (namespace, key)).fetchone()

    def put(self, namespace: str, key: str, _replace: bool = False, **fields) -> None:
        """First write wins (INSERT OR IGNORE); refresh mode replaces the entry."""
        vals = [fields.get(c) for c in _COLS]
        verb = "INSERT OR REPLACE" if _replace else "INSERT OR IGNORE"
        self.con.execute(
            f"{verb} INTO responses(namespace,cache_key,{','.join(_COLS)},created_at) "
            f"VALUES (?,?,{','.join('?' * len(_COLS))},?)",
            (namespace, key, *vals, iso_ms()))

    def all(self):
        return self.con.execute("SELECT * FROM responses ORDER BY rowid").fetchall()

    def stats(self):
        return self.con.execute(
            "SELECT namespace, system, COUNT(*) AS n, SUM(invalidated_at IS NOT NULL) AS inval, SUM(cost_usd) AS cost "
            "FROM responses GROUP BY namespace, system ORDER BY namespace, system").fetchall()

    def invalidate(self, system: str | None, after: str | None, reason: str) -> int:
        where, args = ["invalidated_at IS NULL"], []
        if system:
            where.append("system=?")
            args.append(system)
        if after:
            where.append("t_received>=?")
            args.append(after)
        cur = self.con.execute(
            f"UPDATE responses SET invalidated_at=?, invalidated_reason=? WHERE {' AND '.join(where)}",
            (iso_ms(), reason, *args))
        return cur.rowcount
