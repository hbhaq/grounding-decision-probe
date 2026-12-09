"""state.sqlite: job plan, attempts, parses, system state and controls (manual 15).

WAL mode with synchronous=FULL, so a committed result survives a crash or power loss.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

FINAL_STATES = ("succeeded", "protocol_failure", "failed")
JOB_STATES = ("planned", "leased", "retry_wait", "invalid_rerun") + FINAL_STATES

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS examples (
  claim_id TEXT PRIMARY KEY, set_name TEXT, dataset TEXT, part TEXT, grp TEXT, label INTEGER,
  length_tercile INTEGER, doc_tokens INTEGER, claim_tokens INTEGER, truncated INTEGER,
  doc_sha256 TEXT, claim_sha256 TEXT, order_position INTEGER,
  consistency INTEGER, wording INTEGER, latency INTEGER
);
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, claim_id TEXT, system TEXT, wording TEXT, run INTEGER, phase TEXT,
  replicate_tag TEXT, request_sha256 TEXT, cache_key TEXT, seq INTEGER, block INTEGER,
  state TEXT NOT NULL DEFAULT 'planned', lease_until REAL, next_attempt_at REAL,
  cycles INTEGER DEFAULT 0, tries_in_cycle INTEGER DEFAULT 0, invalid_reruns INTEGER DEFAULT 0,
  attempts INTEGER DEFAULT 0, counted_attempt_id TEXT, est_input_tokens INTEGER, est_cost REAL,
  first_sent_at REAL, updated_at TEXT
);
CREATE INDEX IF NOT EXISTS jobs_sched ON jobs(system, state, seq);
CREATE INDEX IF NOT EXISTS jobs_phase ON jobs(system, phase, state, block);
CREATE TABLE IF NOT EXISTS attempts (
  attempt_id TEXT PRIMARY KEY, job_id TEXT, attempt_no INTEGER, claim_id TEXT, system TEXT, phase TEXT,
  wording TEXT, run INTEGER, source TEXT, status TEXT,
  host TEXT, pid INTEGER, boot_id TEXT,
  t_sent TEXT, t_received TEXT, latency_ms REAL, latency_total_ms REAL, retries INTEGER,
  http_status INTEGER, error_class TEXT, valid INTEGER, validity_reason TEXT,
  p_supported REAL, parser_version TEXT, model_id_sent TEXT, model_id_returned TEXT,
  request_sha256 TEXT, response_sha256 TEXT, raw_path TEXT, raw_sha256 TEXT, vendor_request_id TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cached_tokens INTEGER, cost_usd REAL, cost_status TEXT,
  est_cost REAL, truncated INTEGER, key_alias TEXT, paused_before INTEGER,
  stale INTEGER DEFAULT 0, cache_key TEXT, origin_run_id TEXT, origin_attempt_id TEXT, origin_t_received TEXT,
  trace_id TEXT, counted INTEGER DEFAULT 0, flags TEXT, logged INTEGER DEFAULT 0, created_at TEXT
);
CREATE INDEX IF NOT EXISTS attempts_job ON attempts(job_id);
CREATE INDEX IF NOT EXISTS attempts_status ON attempts(status);
CREATE TABLE IF NOT EXISTS parses (
  attempt_id TEXT, parser_version TEXT, p_supported REAL, model_id_returned TEXT,
  input_tokens INTEGER, output_tokens INTEGER, cached_tokens INTEGER, error_class TEXT, reason TEXT,
  flags TEXT, at TEXT, PRIMARY KEY (attempt_id, parser_version)
);
CREATE TABLE IF NOT EXISTS system_state (
  system TEXT PRIMARY KEY, paused INTEGER DEFAULT 0, reason TEXT, since TEXT, detail TEXT,
  breaker_state TEXT DEFAULT 'closed', breaker_until REAL, breaker_opened_at REAL,
  check_pending INTEGER DEFAULT 0, consecutive_transport INTEGER DEFAULT 0, consecutive_bad_request INTEGER DEFAULT 0,
  paused_ever INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS control (
  id INTEGER PRIMARY KEY AUTOINCREMENT, system TEXT, action TEXT, who TEXT, why TEXT, at TEXT, processed INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS heartbeat (id INTEGER PRIMARY KEY CHECK (id = 1), at REAL, at_iso TEXT, pid INTEGER, host TEXT, boot_id TEXT);
CREATE TABLE IF NOT EXISTS alerts_sent (cause TEXT PRIMARY KEY, at REAL);
CREATE TABLE IF NOT EXISTS budget_alerts (scope TEXT, fraction REAL, at TEXT, PRIMARY KEY (scope, fraction));
"""


class StateDB:
    def __init__(self, path: str | Path, readonly: bool = False):
        self.path = Path(path)
        if readonly:
            self.con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, isolation_level=None)
        else:
            self.con = sqlite3.connect(self.path, isolation_level=None, timeout=30)
            self.con.execute("PRAGMA journal_mode=WAL")
            self.con.execute("PRAGMA synchronous=FULL")
            self.con.executescript(SCHEMA)
        self.con.row_factory = sqlite3.Row

    def close(self):
        self.con.close()

    @contextmanager
    def tx(self):
        self.con.execute("BEGIN IMMEDIATE")
        try:
            yield self.con
            self.con.execute("COMMIT")
        except BaseException:
            self.con.execute("ROLLBACK")
            raise

    def q(self, sql: str, args=()) -> list[sqlite3.Row]:
        return self.con.execute(sql, args).fetchall()

    def one(self, sql: str, args=()):
        return self.con.execute(sql, args).fetchone()

    def meta(self, key: str, default=None):
        r = self.one("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(r[0]) if r else default

    def set_meta(self, key: str, value) -> None:
        self.con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    def system_state(self, s: str) -> sqlite3.Row:
        r = self.one("SELECT * FROM system_state WHERE system=?", (s,))
        if r is None:
            self.con.execute("INSERT OR IGNORE INTO system_state(system) VALUES (?)", (s,))
            r = self.one("SELECT * FROM system_state WHERE system=?", (s,))
        return r

    def update_system(self, s: str, **fields) -> None:
        self.system_state(s)
        sets = ",".join(f"{k}=?" for k in fields)
        self.con.execute(f"UPDATE system_state SET {sets} WHERE system=?", (*fields.values(), s))
