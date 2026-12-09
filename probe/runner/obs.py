"""Logs, traces, hash-chained call log, deviations and alerts (manual 19, 20).

Keys and authorisation headers are never logged; document and claim text never
appear in these files (they live only in the raw archive).
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import time
import urllib.request
from pathlib import Path

from ..util import append_line, canonical_json, iso_ms, sha256_bytes

FORBIDDEN_FIELDS = {"doc", "claim", "document", "authorization", "api_key", "x-goog-api-key"}


def _clean(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if k.lower() not in FORBIDDEN_FIELDS}


class RunLogs:
    def __init__(self, run_dir: Path, run_id: str, alert_cfg: dict | None = None, state=None, console=True):
        self.dir = Path(run_dir)
        self.run_id = run_id
        self.events_path = self.dir / "events.jsonl"
        self.traces_path = self.dir / "traces.jsonl"
        self.metrics_path = self.dir / "metrics.jsonl"
        self.calls_path = self.dir / "calls.jsonl"
        self.alerts_path = self.dir / "alerts.jsonl"
        self.deviations_path = self.dir / "deviations.md"
        self.alert_cfg = alert_cfg or {}
        self.state = state
        self.console = console
        self._trace_f = None
        self._last_call_hash = None

    # ------------------------------------------------------------------ events
    def event(self, event: str, level: str = "info", system=None, job_id=None, attempt_id=None, phase=None,
              trace_id=None, **fields) -> None:
        rec = {"ts": iso_ms(), "level": level, "run_id": self.run_id, "job_id": job_id, "attempt_id": attempt_id,
               "trace_id": trace_id or job_id, "system": system, "phase": phase, "event": event,
               "fields": _clean(fields)}
        append_line(self.events_path, json.dumps(rec, sort_keys=True, default=str), fsync=False)

    # ------------------------------------------------------------------ traces
    def span(self, trace_id: str, name: str, start: float, end: float, parent: str | None = None,
             span_id: str | None = None, **attrs) -> str:
        sid = span_id or secrets.token_hex(8)
        rec = {"trace_id": trace_id, "span_id": sid, "parent_span_id": parent, "name": name,
               "start": iso_from_epoch(start), "end": iso_from_epoch(end),
               "duration_ms": round((end - start) * 1000, 3), "attributes": _clean(attrs)}
        if self._trace_f is None:
            self._trace_f = open(self.traces_path, "a", encoding="utf-8")
        self._trace_f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        self._trace_f.flush()
        return sid

    def close(self):
        if self._trace_f:
            self._trace_f.close()
            self._trace_f = None

    # ------------------------------------------------------------------ calls.jsonl hash chain
    def _tail_hash(self) -> str | None:
        if self._last_call_hash is not None:
            return self._last_call_hash
        if not self.calls_path.exists() or self.calls_path.stat().st_size == 0:
            return None
        last = None
        with open(self.calls_path, "rb") as f:
            for line in f:
                if line.strip():
                    last = line.rstrip(b"\n")
        self._last_call_hash = sha256_bytes(last) if last else None
        return self._last_call_hash

    def append_call(self, record: dict) -> str:
        rec = dict(record)
        rec["prev_hash"] = self._tail_hash()
        line = canonical_json(rec)
        append_line(self.calls_path, line.decode("utf-8"), fsync=True)
        self._last_call_hash = sha256_bytes(line)
        return self._last_call_hash

    # ------------------------------------------------------------------ metrics
    def metrics(self, snapshot: dict) -> None:
        append_line(self.metrics_path, json.dumps({"ts": iso_ms(), "run_id": self.run_id, **snapshot},
                                                  sort_keys=True, default=str), fsync=False)

    # ------------------------------------------------------------------ deviations
    def deviation(self, what: str, why: str, who: str | None = None) -> None:
        who = who or os.environ.get("PROBE_OPERATOR") or os.environ.get("USER") or "unknown"
        new = not self.deviations_path.exists()
        with open(self.deviations_path, "a", encoding="utf-8") as f:
            if new:
                f.write(f"# Deviations: run {self.run_id}\n\n| Time (UTC) | Who | What | Why |\n|---|---|---|---|\n")
            f.write(f"| {iso_ms()} | {who} | {what.replace('|', '/')} | {why.replace('|', '/')} |\n")
            f.flush()
            os.fsync(f.fileno())

    # ------------------------------------------------------------------ alerts
    def alert(self, cause: str, text: str, force: bool = False) -> bool:
        """Send to PROBE_ALERT_WEBHOOK at most once per `repeat_s` per cause. Returns True if sent."""
        repeat = float(self.alert_cfg.get("repeat_s", 900))
        now = time.time()
        if self.state is not None and not force:
            r = self.state.one("SELECT at FROM alerts_sent WHERE cause=?", (cause,))
            if r and now - r[0] < repeat:
                return False
        if self.state is not None:
            self.state.con.execute("INSERT OR REPLACE INTO alerts_sent VALUES (?,?)", (cause, now))
        msg = f"[grounding-probe {self.run_id}] {text}"
        append_line(self.alerts_path, json.dumps({"ts": iso_ms(), "cause": cause, "text": msg}), fsync=False)
        self.event("alert", level="warning", cause=cause, text=text)
        url = os.environ.get(self.alert_cfg.get("webhook_env", "PROBE_ALERT_WEBHOOK"))
        if url:
            try:
                req = urllib.request.Request(url, data=json.dumps({"text": msg}).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10).read()
            except Exception as e:  # an alert failure must never stop the run
                self.event("alert_failed", level="error", cause=cause, error=str(e))
        if self.console:
            print(f"ALERT {msg}", file=sys.stderr, flush=True)
        return True


def iso_from_epoch(t: float) -> str:
    from datetime import datetime, timezone

    return iso_ms(datetime.fromtimestamp(t, tz=timezone.utc))


def verify_chain(calls_path: Path, manifest_sha: str | None = None) -> tuple[bool, str]:
    """The chain must start at the run manifest's hash and be unbroken to the last line."""
    prev = None
    n = 0
    with open(calls_path, "rb") as f:
        for i, raw in enumerate(f):
            line = raw.rstrip(b"\n")
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("prev_hash") != prev:
                return False, f"line {i + 1}: prev_hash mismatch"
            if i == 0 and manifest_sha is not None:
                if rec.get("type") != "run_manifest" or rec.get("sha256") != manifest_sha:
                    return False, "first line is not the run manifest hash"
            prev = sha256_bytes(line)
            n += 1
    return True, f"{n} lines, head {prev}"
