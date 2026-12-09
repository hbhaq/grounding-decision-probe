"""Idempotent pipeline stages (manual 16.6).

Each stage records the hashes of its inputs, its code version and the hashes of its
outputs. A stage is skipped when its inputs and code version are unchanged and every
recorded output still exists with the recorded hash.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Callable

from .util import canonical_json, iso_ms, sha256_bytes, sha256_file

SCHEMA = """
CREATE TABLE IF NOT EXISTS stages (
  name TEXT PRIMARY KEY,
  code_version TEXT NOT NULL,
  inputs_hash TEXT NOT NULL,
  inputs_json TEXT NOT NULL,
  outputs_json TEXT NOT NULL,
  started_at TEXT, finished_at TEXT, duration_s REAL
);
CREATE TABLE IF NOT EXISTS stage_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT, action TEXT, code_version TEXT, inputs_hash TEXT, outputs_json TEXT, at TEXT
);
"""


class StageStore:
    def __init__(self, db_path: str | Path, on_event: Callable[[str, dict], None] | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path, isolation_level=None)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=FULL")
        self.con.executescript(SCHEMA)
        self.on_event = on_event or (lambda e, f: None)

    def close(self):
        self.con.close()

    def _outputs_intact(self, outputs: dict) -> bool:
        for p, h in outputs.items():
            if not Path(p).exists() or sha256_file(p) != h:
                return False
        return True

    def run(self, name: str, code_version: str, inputs: dict, fn: Callable[[], list[str | Path]],
            force: bool = False) -> tuple[bool, dict]:
        """Run `fn` unless the stage is up to date. `fn` returns the output paths.
        Returns (ran, outputs{path: sha256})."""
        inputs_hash = sha256_bytes(canonical_json(inputs))
        row = self.con.execute(
            "SELECT code_version, inputs_hash, outputs_json FROM stages WHERE name=?", (name,)
        ).fetchone()
        if row and not force and row[0] == code_version and row[1] == inputs_hash:
            outputs = json.loads(row[2])
            if self._outputs_intact(outputs):
                self.con.execute(
                    "INSERT INTO stage_history(name,action,code_version,inputs_hash,outputs_json,at) VALUES (?,?,?,?,?,?)",
                    (name, "skipped", code_version, inputs_hash, row[2], iso_ms()),
                )
                self.on_event("stage_skipped", {"stage": name})
                return False, outputs
        t0 = time.time()
        started = iso_ms()
        paths = fn() or []
        outputs = {str(Path(p)): sha256_file(p) for p in paths}
        oj = json.dumps(outputs, sort_keys=True)
        self.con.execute(
            "INSERT OR REPLACE INTO stages(name,code_version,inputs_hash,inputs_json,outputs_json,started_at,finished_at,duration_s)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (name, code_version, inputs_hash, json.dumps(inputs, sort_keys=True), oj, started, iso_ms(), time.time() - t0),
        )
        self.con.execute(
            "INSERT INTO stage_history(name,action,code_version,inputs_hash,outputs_json,at) VALUES (?,?,?,?,?,?)",
            (name, "ran", code_version, inputs_hash, oj, iso_ms()),
        )
        self.on_event("stage_completed", {"stage": name, "duration_s": round(time.time() - t0, 3)})
        return True, outputs

    def records(self) -> list[dict]:
        cur = self.con.execute("SELECT name, code_version, inputs_hash, inputs_json, outputs_json, finished_at FROM stages")
        return [
            {"name": r[0], "code_version": r[1], "inputs_hash": r[2], "inputs": json.loads(r[3]),
             "outputs": json.loads(r[4]), "finished_at": r[5]}
            for r in cur.fetchall()
        ]
