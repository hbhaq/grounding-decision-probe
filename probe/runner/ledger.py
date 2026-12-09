"""Spend ledger shared by every run of the probe (manual 18).

The caps cover all runs together, so the ledger lives at <home>/ledger.sqlite, not in
one run's state database. One row per attempt holds its current status; every change
is also written to an append-only history table.

Statuses: reserved (estimate before sending), confirmed (billed tokens x frozen price),
unconfirmed (orphaned or timed out: kept at the estimate), released (not billed), and
reused (a cache hit: zero new spend, original cost kept for reporting).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..util import iso_ms

COUNTED = ("reserved", "confirmed", "unconfirmed")


class Ledger:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, isolation_level=None, timeout=30)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=FULL")
        self.con.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger (
              attempt_id TEXT PRIMARY KEY, run_id TEXT, vendor TEXT, system TEXT, phase TEXT,
              status TEXT, estimate REAL, amount REAL, original_cost REAL, at TEXT
            );
            CREATE INDEX IF NOT EXISTS ledger_vendor ON ledger(vendor, status);
            CREATE TABLE IF NOT EXISTS ledger_history (
              id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id TEXT, run_id TEXT, vendor TEXT, system TEXT,
              status TEXT, amount REAL, at TEXT
            );
            """
        )

    def close(self):
        self.con.close()

    def _hist(self, attempt_id, run_id, vendor, system, status, amount):
        self.con.execute(
            "INSERT INTO ledger_history(attempt_id,run_id,vendor,system,status,amount,at) VALUES (?,?,?,?,?,?,?)",
            (attempt_id, run_id, vendor, system, status, amount, iso_ms()),
        )

    def spent(self, vendor: str | None = None, run_id: str | None = None) -> dict:
        """Sums by status, for one vendor or all."""
        where, args = [], []
        if vendor:
            where.append("vendor=?")
            args.append(vendor)
        if run_id:
            where.append("run_id=?")
            args.append(run_id)
        w = ("WHERE " + " AND ".join(where)) if where else ""
        out = {"reserved": 0.0, "confirmed": 0.0, "unconfirmed": 0.0, "released": 0.0, "reused": 0.0, "reused_original": 0.0}
        for status, amt, orig in self.con.execute(
            f"SELECT status, COALESCE(SUM(amount),0), COALESCE(SUM(original_cost),0) FROM ledger {w} GROUP BY status", args
        ):
            out[status] = amt
            if status == "reused":
                out["reused_original"] = orig
        out["committed"] = out["reserved"] + out["confirmed"] + out["unconfirmed"]
        return out

    def gate(self, vendor: str, estimate: float, vendor_cap: float, total_cap: float) -> tuple[bool, str]:
        v = self.spent(vendor)["committed"]
        t = self.spent()["committed"]
        if v + estimate > vendor_cap + 1e-12:
            return False, f"vendor {vendor}: {v:.4f} + {estimate:.5f} > cap {vendor_cap}"
        if t + estimate > total_cap + 1e-12:
            return False, f"total: {t:.4f} + {estimate:.5f} > cap {total_cap}"
        return True, ""

    def reserve(self, attempt_id, run_id, vendor, system, phase, estimate) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            (attempt_id, run_id, vendor, system, phase, "reserved", estimate, estimate, None, iso_ms()),
        )
        self._hist(attempt_id, run_id, vendor, system, "reserved", estimate)

    def settle(self, attempt_id: str, status: str, amount: float, original_cost: float | None = None) -> None:
        row = self.con.execute("SELECT run_id, vendor, system FROM ledger WHERE attempt_id=?", (attempt_id,)).fetchone()
        if row is None:
            return
        self.con.execute(
            "UPDATE ledger SET status=?, amount=?, original_cost=?, at=? WHERE attempt_id=?",
            (status, amount, original_cost, iso_ms(), attempt_id),
        )
        self._hist(attempt_id, row[0], row[1], row[2], status, amount)

    def reused(self, attempt_id, run_id, vendor, system, phase, original_cost) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)",
            (attempt_id, run_id, vendor, system, phase, "reused", 0.0, 0.0, original_cost, iso_ms()),
        )
        self._hist(attempt_id, run_id, vendor, system, "reused", 0.0)

    def status_of(self, attempt_id: str) -> str | None:
        r = self.con.execute("SELECT status FROM ledger WHERE attempt_id=?", (attempt_id,)).fetchone()
        return r[0] if r else None

    def by_vendor_day(self) -> list[tuple]:
        return self.con.execute(
            "SELECT vendor, substr(at,1,10) AS day, status, SUM(amount) FROM ledger GROUP BY vendor, day, status ORDER BY vendor, day"
        ).fetchall()
