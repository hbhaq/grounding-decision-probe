"""probe run: the scheduler, job state machine, retries, spend gate, cache, watchdog,
metrics, traces and alerts (manual 15 to 19).

Running it again at any time is safe: it always works through "planned jobs minus
succeeded jobs" in the planned order, and a succeeded job is never sent again.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import faulthandler
import fcntl
import io
import json
import os
import random
import signal
import sys
import time
import traceback
import uuid
from pathlib import Path

from ..adapters import (INVALID, PAUSING, RETRYABLE, build_request, classify_http, make_client,
                        request_hash_from_archive, retry_after_s, send)
from ..cache import DEBUG_NS, RESULTS_NS, ResponseCache
from ..config import Config
from ..parsers import PARSER_VERSIONS, parse_archive, parse_response
from ..sampler.sample import load_manifest
from ..util import (boot_id, host_id, iso_ms, parse_iso, read_gz_json, sha256_bytes, sha256_file,
                    write_gz_json)
from .ledger import Ledger
from .obs import RunLogs
from .plan import git_info
from .state import FINAL_STATES, StateDB

TRANSPORT = {"timeout", "network", "rate_limited", "server"}


class DriftError(SystemExit):
    pass


def expected_model(cfg: Config, s: str) -> str:
    sc = cfg.system(s)
    return sc.get("model_returned") or sc["model"]


def compute_cost(cfg: Config, s: str, parsed) -> float:
    p = cfg.price(s)
    inp = parsed.input_tokens or 0
    cached = parsed.cached_tokens or 0
    cw = parsed.cache_write_tokens or 0
    uncached = max(0, inp - cached - cw)
    out = parsed.output_tokens or 0
    return (uncached * p["input"] + cached * p["cached_input"] + cw * p.get("cache_write", p["input"])
            + out * p["output"]) / 1e6


def acquire_lock(run_dir: Path):
    fd = os.open(run_dir / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit(f"another runner holds the lock on {run_dir}")
    os.ftruncate(fd, 0)
    os.write(fd, f"{host_id()} {os.getpid()} {boot_id()}\n".encode())
    return fd


class Runner:
    def __init__(self, cfg: Config, run_id: str, phases: list[str] | None = None, systems: list[str] | None = None,
                 cache_mode: str | None = None, allow_code_change: bool = False, allow_dirty: bool = False,
                 exit_when_blocked: bool = False, console: bool = True):
        self.cfg = cfg
        self.run_id = run_id
        self.run_dir = cfg.runs_dir / run_id
        if not (self.run_dir / "run_manifest.json").exists():
            raise SystemExit(f"run {run_id} not found under {cfg.runs_dir}")
        self.lock_fd = acquire_lock(self.run_dir)
        self.rm = json.loads((self.run_dir / "run_manifest.json").read_text())
        self.kind = self.rm["kind"]
        self.state = StateDB(self.run_dir / "state.sqlite")
        self.ledger = Ledger(cfg.home / "ledger.sqlite")
        self.cache = ResponseCache(cfg.cache_dir / "responses.sqlite")
        self.logs = RunLogs(self.run_dir, run_id, cfg.raw["alerts"], self.state, console=console)
        self.console = console
        all_systems = self.state.meta("systems")
        self.systems = [s for s in all_systems if not systems or s in systems]
        self.phases = phases
        self.cache_mode = cache_mode or self.rm["cache_mode"]
        if self.kind != "results":
            self.cache_reads, self.cache_writes, self.cache_ns = False, True, DEBUG_NS
        else:
            self.cache_reads = self.cache_mode in ("read-write", "read-only")
            self.cache_writes = self.cache_mode in ("read-write", "refresh")
            self.cache_ns = RESULTS_NS
        self.allow_code_change = allow_code_change
        self.allow_dirty = allow_dirty
        self.exit_when_blocked = exit_when_blocked
        self.r = cfg.runner
        self.examples = {m["claim_id"]: m for m in load_manifest(cfg.home / self.rm["sample_manifest"]["path"])}
        self.window = (parse_iso(self.rm["run_window"]["start"]), parse_iso(self.rm["run_window"]["end"]))
        self.inflight: dict[str, set] = {s: set() for s in self.systems}
        self.inflight_jobs: dict[str, str] = {}  # job_id -> system
        self.window_outcomes = {s: collections.deque(maxlen=self.r["breaker_window"]) for s in self.systems}
        self.completions = {s: collections.deque(maxlen=20000) for s in self.systems}  # (t, kind)
        self.latencies = {s: collections.deque(maxlen=500) for s in self.systems}
        self.errors = {s: collections.deque(maxlen=5000) for s in self.systems}  # (t, class)
        self.attempt_times = {s: collections.deque(maxlen=5000) for s in self.systems}
        self.cache_counts = {s: {"hit": 0, "miss": 0, "stale": 0, "refused": 0, "usd_saved": 0.0} for s in self.systems}
        self.completed_since_projection = {s: 0 for s in self.systems}
        self.stale_hits: list[dict] = []
        self.last_final_at = time.time()
        self.started_at = time.time()
        self.stop = False
        self.exit_code = 0
        self.client = None
        self.host, self.pid, self.boot = host_id(), os.getpid(), boot_id()

    # ================================================================== startup
    def check_drift(self) -> None:
        rm, cfg = self.rm, self.cfg
        problems = []
        from .plan import experiment_hash

        if rm["config"]["experiment_sha256"] != experiment_hash(cfg):
            problems.append("experiment config changed (systems, models, endpoints, params, dataset, seed or phases)")
        if rm["prompts"]["sha256"] != cfg.hashes["prompts"]:
            problems.append("prompts hash changed")
        # Non-request config (caps, key aliases, timeouts, alerts) and price-table changes are allowed
        # but recorded, once per new hash.
        for key, cur, label in (("config", cfg.hashes["config"], "config"), ("price_table", cfg.hashes["price_table"], "price table")):
            if rm[key]["sha256"] != cur and self.state.meta(f"seen_{key}") != cur:
                self.logs.deviation(f"{label} hash changed after planning: {rm[key]['sha256'][:12]} -> {cur[:12]} "
                                    "(no request changed)", "operator edit, e.g. cap raise or key alias swap")
                self.state.set_meta(f"seen_{key}", cur)
        mp = cfg.home / rm["sample_manifest"]["path"]
        if not mp.exists() or sha256_file(mp) != rm["sample_manifest"]["sha256"]:
            problems.append("sample manifest missing or changed")
        if (os.environ.get("PROBE_ENDPOINT_OVERRIDE") or None) != rm.get("endpoint_override"):
            problems.append("endpoint override differs from the one the run was planned with")
        if problems:
            raise DriftError("refusing to resume: " + "; ".join(problems) +
                             ". A changed request is a new experiment: plan a new run ID (manual 15.6).")
        bad = 0
        for j in self.state.q("SELECT job_id, claim_id, system, wording, request_sha256 FROM jobs WHERE state NOT IN (?,?,?)",
                              FINAL_STATES):
            ex = self.examples[j["claim_id"]]
            if build_request(cfg, j["system"], ex["doc"], ex["claim"], j["wording"]).request_sha256 != j["request_sha256"]:
                bad += 1
        if bad:
            raise DriftError(f"refusing to resume: {bad} pending jobs would send a different request than planned")
        gi = git_info()
        if gi["dirty"] and not self.allow_dirty:
            raise SystemExit("working tree has uncommitted changes; the runner only runs from a clean, committed tree")
        if gi["dirty"]:
            self.logs.deviation("runner started from a working tree with uncommitted changes", "--allow-dirty")
        planned_commit = rm["repository"].get("commit")
        if gi["commit"] != planned_commit:
            if not self.allow_code_change:
                raise DriftError(f"code changed since planning ({planned_commit} -> {gi['commit']}); "
                                 "if no request changes, rerun with --allow-code-change")
            last = self.state.meta("last_code_commit")
            if last != gi["commit"]:
                self.logs.deviation(f"code change during run: {planned_commit} -> {gi['commit']}",
                                    "--allow-code-change (no request hash changed)")
                self.state.set_meta("last_code_commit", gi["commit"])

    def recover(self) -> None:
        now = time.time()
        # Archived-but-uncommitted responses are committed; others are orphaned.
        for a in self.state.q("SELECT * FROM attempts WHERE status='sending'"):
            job = self.state.one("SELECT * FROM jobs WHERE job_id=?", (a["job_id"],))
            rel = Path("runs") / self.run_id / "raw" / a["system"] / f"{a['attempt_id']}.json.gz"
            path = self.cfg.home / rel
            if path.exists():
                try:
                    archive = read_gz_json(path)
                    self.finish(job, a["attempt_id"], archive, str(rel), sha256_file(path), recovered=True)
                    self.logs.event("orphan_recovered", system=a["system"], job_id=a["job_id"], attempt_id=a["attempt_id"])
                    continue
                except Exception as e:  # corrupt partial file: treat as orphaned
                    self.logs.event("orphan_archive_unreadable", level="error", attempt_id=a["attempt_id"], error=str(e))
            with self.state.tx() as con:
                con.execute("UPDATE attempts SET status='orphaned', cost_status='unconfirmed', cost_usd=est_cost, "
                            "error_class='orphaned' WHERE attempt_id=?", (a["attempt_id"],))
                if job and job["state"] == "leased":
                    con.execute("UPDATE jobs SET state='planned', lease_until=NULL, updated_at=? WHERE job_id=?",
                                (iso_ms(), a["job_id"]))
            self.ledger.settle(a["attempt_id"], "unconfirmed", a["est_cost"] or 0.0)
            self.logs.event("lease_reaped", system=a["system"], job_id=a["job_id"], attempt_id=a["attempt_id"],
                            note="request may have been in flight: kept as unconfirmed spend")
        # Reservations with no attempt row (crash between reserve and insert) are released.
        for (aid,) in self.ledger.con.execute("SELECT attempt_id FROM ledger WHERE run_id=? AND status='reserved'",
                                              (self.run_id,)).fetchall():
            if not self.state.one("SELECT 1 FROM attempts WHERE attempt_id=?", (aid,)):
                self.ledger.settle(aid, "released", 0.0)
        with self.state.tx() as con:
            n = con.execute("UPDATE jobs SET state='planned', lease_until=NULL WHERE state='leased'").rowcount
            # Jobs parked after 3 retry cycles are retried on the next probe run (manual 17.2).
            con.execute("UPDATE jobs SET cycles=0, tries_in_cycle=0, next_attempt_at=? "
                        "WHERE state='retry_wait' AND cycles>=?", (now, self.r["max_cycles"]))
        if n:
            self.logs.event("lease_reaped", count=n)
        # Attempts committed but not yet in calls.jsonl (crash between commit and append).
        for a in self.state.q("SELECT * FROM attempts WHERE logged=0 AND status IN ('done','orphaned') ORDER BY created_at"):
            self.log_call(a)

    # ================================================================== leasing
    def system_paused(self, s: str) -> bool:
        return bool(self.state.system_state(s)["paused"])

    def phase_filter_sql(self) -> tuple[str, list]:
        if not self.phases:
            return "", []
        return f" AND phase IN ({','.join('?' * len(self.phases))})", list(self.phases)

    def current_phase(self, s: str) -> str | None:
        pf, pa = self.phase_filter_sql()
        r = self.state.one(f"SELECT phase FROM jobs WHERE system=? AND state IN ('planned','leased','invalid_rerun'){pf} "
                           "ORDER BY seq LIMIT 1", (s, *pa))
        return r[0] if r else None

    def phase_concurrency(self, phase: str | None) -> int:
        if phase == "smoke" or phase is None:
            return 4
        try:
            return int(self.cfg.phase(phase).get("concurrency", 4))
        except KeyError:
            return 4

    def main_block_floor(self) -> int | None:
        floors = []
        for s in self.systems:
            if self.system_paused(s):
                continue
            r = self.state.one("SELECT MIN(block) FROM jobs WHERE system=? AND phase='main' AND "
                               "state IN ('planned','leased','invalid_rerun')", (s,))
            if r and r[0] is not None:
                floors.append(r[0])
        return min(floors) if floors else None

    def lease(self, s: str):
        st = self.state.system_state(s)
        now = time.time()
        n_inflight = len(self.inflight[s])
        if st["paused"]:
            if st["reason"] != "breaker" or now < (st["breaker_until"] or 0) or n_inflight:
                return None
            if now - (st["breaker_opened_at"] or now) > self.r["breaker_max_s"]:
                self.state.update_system(s, reason="breaker_exhausted")
                self.logs.event("breaker_exhausted", level="error", system=s)
                self.logs.alert(f"breaker_exhausted:{s}", f"system {s} still failing after "
                                f"{self.r['breaker_max_s'] // 60} min of circuit-breaker probes; stays paused")
                return None
            self.state.update_system(s, breaker_state="half_open")
        if (st["check_pending"] or st["breaker_state"] == "half_open") and n_inflight:
            return None
        phase = self.current_phase(s)
        conc = 1 if (st["check_pending"] or st["breaker_state"] == "half_open") else self.phase_concurrency(phase)
        if n_inflight >= conc:
            return None
        pf, pa = self.phase_filter_sql()
        floor = self.main_block_floor() if phase == "main" else None
        limit_block = (floor + self.r["max_blocks_ahead"]) if floor is not None else 10**9
        with self.state.tx() as con:
            row = con.execute(
                f"SELECT * FROM jobs WHERE system=?{pf} AND ("
                " (state IN ('planned','invalid_rerun') AND phase=? AND (phase!='main' OR block<=?))"
                " OR (state='retry_wait' AND next_attempt_at<=? AND cycles<?)"
                ") ORDER BY (state='retry_wait') DESC, seq LIMIT 1",
                (s, *pa, phase or "", limit_block, now, self.r["max_cycles"]),
            ).fetchone()
            if row is None:
                return None
            con.execute("UPDATE jobs SET state='leased', lease_until=?, updated_at=? WHERE job_id=?",
                        (now + self.r["lease_s"], iso_ms(), row["job_id"]))
        self.logs.event("job_leased", system=s, job_id=row["job_id"], phase=row["phase"])
        return row

    # ================================================================== cache
    def try_cache(self, job) -> bool:
        s = job["system"]
        t0 = time.time()
        e = self.cache.get(job["cache_key"], self.cache_ns)
        if e is None:
            self.cache_counts[s]["miss"] += 1
            self.logs.event("cache_miss", system=s, job_id=job["job_id"], phase=job["phase"])
            self.logs.span(job["job_id"], "cache_lookup", t0, time.time(), result="miss", key=job["cache_key"])
            return False
        why = None
        path = self.cfg.home / e["raw_path"]
        archive = None
        if e["endpoint_base"] != self.cfg.endpoint_base(s):
            why = "endpoint differs"
        elif e["system"] != s:
            why = "system differs"
        elif not path.exists() or sha256_file(path) != e["raw_sha256"]:
            why = "archived file missing or hash mismatch"
        else:
            archive = read_gz_json(path)
            if request_hash_from_archive(archive) != job["request_sha256"]:
                why = "archived request does not hash to the job's request"
        parsed = None
        if why is None:
            parsed = parse_archive(self.cfg.system(s)["parser"], archive, self.cfg.system(s).get("question_name", "supported"))
            if parsed.error_class or parsed.p_supported is None or not 0 <= parsed.p_supported <= 1:
                why = f"current parser rejects the response ({parsed.reason})"
            elif not self.model_ok(s, parsed.model_id_returned) or not self.model_ok(s, e["model_id_returned"]):
                why = f"model {parsed.model_id_returned!r} differs from pinned"
        if why:
            self.cache_counts[s]["refused"] += 1
            self.logs.event("cache_refused", level="warning", system=s, job_id=job["job_id"], reason=why,
                            origin_attempt_id=e["origin_attempt_id"])
            self.logs.span(job["job_id"], "cache_lookup", t0, time.time(), result="refused", reason=why)
            return False
        origin_t = parse_iso(e["t_received"])
        stale = not (self.window[0] <= origin_t <= self.window[1])
        attempt_id = uuid.uuid4().hex
        st = self.state.system_state(s)
        with self.state.tx() as con:
            con.execute(
                "INSERT INTO attempts(attempt_id,job_id,attempt_no,claim_id,system,phase,wording,run,source,status,host,pid,boot_id,"
                "t_sent,t_received,latency_ms,latency_total_ms,retries,http_status,error_class,valid,validity_reason,p_supported,"
                "parser_version,model_id_sent,model_id_returned,request_sha256,response_sha256,raw_path,raw_sha256,vendor_request_id,"
                "input_tokens,output_tokens,cached_tokens,cost_usd,cost_status,est_cost,truncated,key_alias,paused_before,stale,"
                "cache_key,origin_run_id,origin_attempt_id,origin_t_received,trace_id,counted,flags,created_at) VALUES "
                "(?,?,?,?,?,?,?,?,'cache','done',?,?,?,?,?,?,?,0,?,NULL,1,NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,'reused',?,?,?,?,?,?,?,?,?,?,1,?,?)",
                (attempt_id, job["job_id"], job["attempts"] + 1, job["claim_id"], s, job["phase"], job["wording"], job["run"],
                 self.host, self.pid, self.boot, archive["timings"]["t_sent"], e["t_received"], e["latency_ms"],
                 e["latency_ms"], 200 if archive.get("response") else None, parsed.p_supported, parsed.parser_version,
                 self.cfg.system(s)["model"], parsed.model_id_returned, job["request_sha256"], e["response_sha256"],
                 e["raw_path"], e["raw_sha256"], archive.get("vendor_request_id"), e["input_tokens"], e["output_tokens"],
                 e["cached_tokens"], e["cost_usd"], 0.0, int(self.examples[job["claim_id"]]["truncated"]),
                 self.active_key(self.cfg.vendor_of(s))["key_alias"], st["paused_ever"], int(stale), job["cache_key"],
                 e["origin_run_id"], e["origin_attempt_id"], e["t_received"], job["job_id"], json.dumps(parsed.flags), iso_ms()),
            )
            con.execute("INSERT OR REPLACE INTO parses VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (attempt_id, parsed.parser_version, parsed.p_supported, parsed.model_id_returned, parsed.input_tokens,
                         parsed.output_tokens, parsed.cached_tokens, None, None, json.dumps(parsed.flags), iso_ms()))
            con.execute("UPDATE jobs SET state='succeeded', counted_attempt_id=?, attempts=attempts+1, lease_until=NULL, "
                        "updated_at=? WHERE job_id=?", (attempt_id, iso_ms(), job["job_id"]))
        self.ledger.reused(attempt_id, self.run_id, self.cfg.vendor_of(s), s, job["phase"], e["cost_usd"])
        self.log_call(self.state.one("SELECT * FROM attempts WHERE attempt_id=?", (attempt_id,)))
        c = self.cache_counts[s]
        c["hit"] += 1
        c["usd_saved"] += e["cost_usd"] or 0.0
        if stale:
            c["stale"] += 1
            self.stale_hits.append({"system": s, "claim_id": job["claim_id"], "phase": job["phase"],
                                    "origin_run_id": e["origin_run_id"], "origin_date": e["t_received"][:10]})
            self.logs.alert(f"stale_cache:{s}", f"system {s}: reusing cached answers from outside the run window "
                            f"(origin {e['t_received'][:10]}); flagged stale on each row")
        self.logs.event("cache_stale_hit" if stale else "cache_hit", system=s, job_id=job["job_id"], attempt_id=attempt_id,
                        phase=job["phase"], origin_run_id=e["origin_run_id"], origin_attempt_id=e["origin_attempt_id"])
        self.logs.span(job["job_id"], "cache_lookup", t0, time.time(), result="stale" if stale else "hit",
                       key=job["cache_key"], origin_attempt_id=e["origin_attempt_id"])
        self.mark_final(s, "cache")
        return True

    def model_ok(self, s: str, returned: str | None) -> bool:
        mc = self.cfg.system(s).get("model_check", "required")
        exp = expected_model(self.cfg, s)
        if returned is None:
            return mc != "required"
        return returned == exp

    # ================================================================== pause / resume
    def pause(self, systems: list[str], reason: str, detail: str = "") -> None:
        for s in systems:
            if s not in self.systems:
                continue
            st = self.state.system_state(s)
            if st["paused"] and st["reason"] == reason:
                continue
            self.state.update_system(s, paused=1, reason=reason, since=iso_ms(), detail=detail, paused_ever=1,
                                     breaker_state="closed" if reason != "breaker" else st["breaker_state"])
            spent = self.ledger.spent(self.cfg.vendor_of(s))
            self.logs.event("system_paused", level="warning", system=s, reason=reason, detail=detail,
                            key_alias=self.active_key(self.cfg.vendor_of(s))["key_alias"])
            self.logs.alert(f"paused:{s}:{reason}", f"system {s} paused ({reason}): {detail}. "
                            f"Vendor spend so far ${spent['committed']:.4f}")

    # ------------------------------------------------------------------ API keys
    def active_key(self, v: str) -> dict:
        keys = self.cfg.vendor_keys(v)
        return keys[min(int(self.state.meta(f"key_index:{v}", 0) or 0), len(keys) - 1)]

    def switch_key(self, v: str, attempt_id: str, detail: str) -> bool:
        """On exhausted quota, move the vendor to its next configured key that is set in the environment.
        Returns True if a key is now in use that differs from the one the failing attempt used."""
        keys = self.cfg.vendor_keys(v)
        row = self.state.one("SELECT key_alias FROM attempts WHERE attempt_id=?", (attempt_id,))
        used = row[0] if row else None
        cur = min(int(self.state.meta(f"key_index:{v}", 0) or 0), len(keys) - 1)
        if used and used != keys[cur]["key_alias"]:
            return True  # another in-flight attempt already switched keys
        for j in range(cur + 1, len(keys)):
            if os.environ.get(keys[j]["key_env"]):
                with self.state.tx():
                    self.state.set_meta(f"key_index:{v}", j)
                old, new = keys[cur]["key_alias"], keys[j]["key_alias"]
                spent = self.ledger.spent(v)
                self.logs.event("key_switched", level="warning", vendor=v, from_alias=old, to_alias=new, detail=detail)
                self.logs.deviation(f"vendor {v}: quota exhausted on key {old}; switched to fallback key {new} "
                                    f"(vendor spend so far ${spent['committed']:.4f})", "automatic key fallback", "runner")
                self.logs.alert(f"key_switched:{v}:{new}", f"{v} key {old} ran out of quota; now using {new}")
                return True
        return False

    def resume(self, s: str, who: str, why: str) -> None:
        st = self.state.system_state(s)
        if not st["paused"]:
            return
        since = parse_iso(st["since"]) if st["since"] else None
        length = (time.time() - since.timestamp()) if since else 0
        self.state.update_system(s, paused=0, reason=None, since=None, detail=None, check_pending=1,
                                 breaker_state="closed", consecutive_transport=0, consecutive_bad_request=0)
        self.window_outcomes[s].clear()
        alias = self.active_key(self.cfg.vendor_of(s))["key_alias"]
        self.logs.event("system_resumed", system=s, after_s=round(length), reason_was=st["reason"], key_alias=alias)
        if length > 900 or st["reason"] in ("quota_exhausted", "auth", "model_changed", "harness_budget", "projection"):
            self.logs.deviation(f"system {s} paused {round(length / 60, 1)} min ({st['reason']}: {st['detail']}); "
                                f"resumed with key alias {alias}", why, who)

    def process_controls(self) -> None:
        for c in self.state.q("SELECT * FROM control WHERE processed=0 ORDER BY id"):
            for s in c["system"].split(","):
                s = s.strip()
                if s not in self.systems:
                    continue
                if c["action"] == "pause":
                    self.pause([s], "manual", c["why"] or "")
                    self.logs.deviation(f"manual pause of system {s}", c["why"] or "", c["who"])
                elif c["action"] == "resume":
                    self.resume(s, c["who"], c["why"] or "manual resume")
            self.state.con.execute("UPDATE control SET processed=1 WHERE id=?", (c["id"],))

    # ================================================================== the attempt
    def log_call(self, a) -> None:
        rec = {k: a[k] for k in a.keys() if k not in ("logged", "host", "pid", "boot_id")}
        rec["type"] = "attempt"
        self.logs.append_call(rec)
        self.state.con.execute("UPDATE attempts SET logged=1 WHERE attempt_id=?", (a["attempt_id"],))

    def mark_final(self, s: str, kind: str) -> None:
        self.last_final_at = time.time()
        self.completions[s].append((self.last_final_at, kind))
        self.completed_since_projection[s] += 1

    async def handle(self, job) -> None:
        s = job["system"]
        jid = job["job_id"]
        try:
            if self.cache_reads and job["cache_key"] and job["phase"] != "warmup":
                if self.try_cache(job):
                    return
            while not self.stop:
                job = self.state.one("SELECT * FROM jobs WHERE job_id=?", (jid,))
                action = await self.one_attempt(job)
                if action["action"] == "retry_now":
                    t0 = time.time()
                    await asyncio.sleep(action["delay"])
                    self.logs.span(jid, "backoff", t0, time.time(), delay_s=round(action["delay"], 3),
                                   why=action.get("why"))
                    continue
                break
        except Exception as e:  # never lose a job: return it to planned
            self.logs.event("worker_error", level="error", system=s, job_id=jid, error=repr(e),
                            tb=traceback.format_exc()[-2000:])
            with self.state.tx() as con:
                con.execute("UPDATE jobs SET state='planned', lease_until=NULL WHERE job_id=? AND state='leased'", (jid,))
            if isinstance(e, DriftError):
                self.stop = True
                self.exit_code = 4
        finally:
            self.inflight[s].discard(jid)
            self.inflight_jobs.pop(jid, None)

    async def one_attempt(self, job) -> dict:
        s = job["system"]
        cfg = self.cfg
        vendor = cfg.vendor_of(s)
        trace = job["job_id"]
        t_lease = time.time()
        est = job["est_cost"]
        ok, why = self.ledger.gate(vendor, est, cfg.vendor(vendor)["cap_usd"], cfg.raw["total_cap_usd"])
        if not ok:
            targets = self.systems if why.startswith("total") else cfg.systems_of_vendor(vendor)
            self.pause(targets, "harness_budget", why)
            with self.state.tx() as con:
                con.execute("UPDATE jobs SET state=CASE WHEN state='leased' THEN 'planned' ELSE state END, lease_until=NULL "
                            "WHERE job_id=?", (job["job_id"],))
            self.logs.span(trace, "lease", t_lease, time.time(), budget_gate="refused", reason=why)
            return {"action": "stop"}
        attempt_id = uuid.uuid4().hex
        attempt_no = job["attempts"] + 1
        st = self.state.system_state(s)
        ex = self.examples[job["claim_id"]]
        req = build_request(cfg, s, ex["doc"], ex["claim"], job["wording"])
        if req.request_sha256 != job["request_sha256"]:
            raise DriftError(f"job {job['job_id']}: request hash differs from plan")
        self.ledger.reserve(attempt_id, self.run_id, vendor, s, job["phase"], est)
        key = self.active_key(vendor)
        now_iso = iso_ms()
        with self.state.tx() as con:
            con.execute(
                "INSERT INTO attempts(attempt_id,job_id,attempt_no,claim_id,system,phase,wording,run,source,status,host,pid,boot_id,"
                "model_id_sent,request_sha256,est_cost,truncated,key_alias,paused_before,cache_key,trace_id,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,'live','sending',?,?,?,?,?,?,?,?,?,?,?,?)",
                (attempt_id, job["job_id"], attempt_no, job["claim_id"], s, job["phase"], job["wording"], job["run"],
                 self.host, self.pid, self.boot, req.model, req.request_sha256, est, int(ex["truncated"]),
                 key["key_alias"], st["paused_ever"], job["cache_key"], trace, now_iso))
            con.execute("UPDATE jobs SET attempts=attempts+1, first_sent_at=COALESCE(first_sent_at, ?), lease_until=? "
                        "WHERE job_id=?", (time.time(), time.time() + self.r["lease_s"], job["job_id"]))
        self.logs.span(trace, "lease", t_lease, time.time(), attempt_id=attempt_id, budget_gate="ok", estimate_usd=est)
        self.logs.event("attempt_sent", system=s, job_id=job["job_id"], attempt_id=attempt_id, phase=job["phase"],
                        attempt_no=attempt_no)
        t_send = time.time()
        try:
            exch = await asyncio.wait_for(send(self.client, cfg, req, key_env=key["key_env"]), timeout=self.r["watchdog_s"])
        except asyncio.TimeoutError:
            from ..adapters import Exchange
            exch = Exchange(url=cfg.endpoint_base(s) + req.path, request_headers={}, body_bytes=req.body_bytes,
                            error="watchdog timeout", error_kind="timeout", t_sent=now_iso, t_received=iso_ms(),
                            latency_ms=round((time.time() - t_send) * 1000, 3))
        self.logs.span(trace, "send", t_send, time.time(), attempt_id=attempt_id, http_status=exch.status,
                       ttfb_ms=exch.ttfb_ms, latency_ms=exch.latency_ms, vendor_request_id=exch.vendor_request_id,
                       error=exch.error)
        archive = exch.to_archive()
        archive.update({"attempt_id": attempt_id, "job_id": job["job_id"], "run_id": self.run_id, "system": s,
                        "attempt_no": attempt_no, "vendor_request_id": exch.vendor_request_id,
                        "request_meta": {"path": req.path, "model": req.model, "headers": req.headers,
                                         "request_sha256": req.request_sha256}})
        t_arch = time.time()
        rel = Path("runs") / self.run_id / "raw" / s / f"{attempt_id}.json.gz"
        raw_sha = write_gz_json(self.cfg.home / rel, archive)
        self.logs.span(trace, "archive", t_arch, time.time(), attempt_id=attempt_id,
                       bytes=(self.cfg.home / rel).stat().st_size)
        return self.finish(job, attempt_id, archive, str(rel), raw_sha)

    def finish(self, job, attempt_id: str, archive: dict, raw_rel: str, raw_sha: str, recovered: bool = False) -> dict:
        """Classify, parse, settle cost and move the job to its next state (one transaction)."""
        t0 = time.time()
        cfg, s = self.cfg, job["system"]
        sc = cfg.system(s)
        vendor = cfg.vendor_of(s)
        resp = archive.get("response")
        status = resp["status"] if resp else None
        body = base64.b64decode(resp["body_b64"]) if resp else b""
        est = job["est_cost"]
        parsed = None
        cls, reason, valid = None, None, 0
        if resp is None:
            cls = archive.get("error_kind") or "network"
            reason = archive.get("error")
        elif 200 <= status < 300:
            parsed = parse_response(sc["parser"], body, sc.get("question_name", "supported"))
            if parsed.error_class:
                cls, reason = parsed.error_class, parsed.reason
            elif not self.model_ok(s, parsed.model_id_returned):
                cls, reason = "model_changed", f"model {parsed.model_id_returned!r} != pinned {expected_model(cfg, s)!r}"
            elif parsed.p_supported is None or not 0 <= parsed.p_supported <= 1:
                cls, reason = "invalid_output", "p_supported outside [0, 1]"
            elif request_hash_from_archive(archive) != job["request_sha256"]:
                cls, reason = "invalid_output", "input hash differs from the sample manifest"
            else:
                valid = 1
        else:
            cls = classify_http(cfg, s, status, body)
            reason = body[:300].decode("utf-8", errors="replace")
        # ---- cost
        if resp is None:
            cost, cost_status, ledger_status = est, "unconfirmed", "unconfirmed"
        elif 200 <= status < 300:
            if parsed is not None and parsed.input_tokens is not None:
                cost, cost_status, ledger_status = compute_cost(cfg, s, parsed), "confirmed", "confirmed"
            else:
                cost, cost_status, ledger_status = est, "unconfirmed", "unconfirmed"
        else:
            cost, cost_status, ledger_status = 0.0, "released", "released"
        # ---- next state
        now = time.time()
        rc = self.r
        action = {"action": "done"}
        new_state, counted = job["state"], 0
        tries, cycles, nxt = job["tries_in_cycle"], job["cycles"], job["next_attempt_at"]
        invalid_reruns = job["invalid_reruns"]
        pause_targets, pause_reason = [], None
        final_kind = None
        st = self.state.system_state(s)
        if valid:
            new_state, counted, tries = "succeeded", 1, 0
            final_kind = "succeeded"
        elif cls in TRANSPORT:
            tries += 1
            if tries <= len(rc["retry_delays_s"]) and not recovered:
                base = rc["retry_delays_s"][tries - 1]
                delay = base * (1 + random.uniform(-rc["retry_jitter"], rc["retry_jitter"]))
                ra = retry_after_s(resp["headers"], rc["retry_after_max_s"]) if resp else None
                if ra is not None:
                    delay = max(delay, ra)
                action = {"action": "retry_now", "delay": delay, "why": cls}
                new_state = "leased"
            else:
                new_state, tries, cycles, nxt = "retry_wait", 0, cycles + 1, now + rc["retry_wait_s"]
        elif cls == "quota_exhausted" and self.switch_key(vendor, attempt_id, (reason or "")[:200]):
            new_state, tries = "planned", 0   # sent again with the next key; no pause
        elif cls in ("quota_exhausted", "auth"):
            new_state, tries = "planned", 0
            pause_targets, pause_reason = cfg.systems_of_vendor(vendor), cls
        elif cls == "model_changed":
            new_state = "planned"
            pause_targets, pause_reason = [s], "model_changed"
        elif cls in ("refused", "invalid_output"):
            if invalid_reruns == 0:
                new_state, invalid_reruns = "invalid_rerun", 1
            else:
                new_state = "protocol_failure"
                final_kind = "protocol_failure"
        else:  # bad_request and anything unmapped
            cls = cls or "bad_request"
            new_state = "failed"
            final_kind = "failed"
        # ---- breaker bookkeeping
        cons_t = st["consecutive_transport"] + 1 if cls in TRANSPORT else 0
        cons_b = st["consecutive_bad_request"] + 1 if cls == "bad_request" else 0
        self.window_outcomes.setdefault(s, collections.deque(maxlen=rc["breaker_window"])).append(cls in TRANSPORT)
        first_sent = job["first_sent_at"] or now
        timings = archive.get("timings", {})
        latency_total = round((now - first_sent) * 1000, 3)
        with self.state.tx() as con:
            con.execute(
                "UPDATE attempts SET status='done', t_sent=?, t_received=?, latency_ms=?, latency_total_ms=?, retries=?, "
                "http_status=?, error_class=?, valid=?, validity_reason=?, p_supported=?, parser_version=?, model_id_returned=?, "
                "response_sha256=?, raw_path=?, raw_sha256=?, vendor_request_id=?, input_tokens=?, output_tokens=?, "
                "cached_tokens=?, cost_usd=?, cost_status=?, counted=?, flags=? WHERE attempt_id=?",
                (timings.get("t_sent"), timings.get("t_received"), timings.get("latency_ms"), latency_total,
                 job["attempts"] - 1 if job["attempts"] else 0, status, cls, valid, reason,
                 parsed.p_supported if parsed else None,
                 parsed.parser_version if parsed else PARSER_VERSIONS[sc["parser"]],
                 parsed.model_id_returned if parsed else None,
                 sha256_bytes(body) if resp else None, raw_rel, raw_sha, archive.get("vendor_request_id"),
                 parsed.input_tokens if parsed else None, parsed.output_tokens if parsed else None,
                 parsed.cached_tokens if parsed else None, cost, cost_status, counted,
                 json.dumps(parsed.flags if parsed else []), attempt_id))
            if parsed is not None:
                con.execute("INSERT OR REPLACE INTO parses VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (attempt_id, parsed.parser_version, parsed.p_supported, parsed.model_id_returned,
                             parsed.input_tokens, parsed.output_tokens, parsed.cached_tokens, parsed.error_class,
                             parsed.reason, json.dumps(parsed.flags), iso_ms()))
            con.execute(
                "UPDATE jobs SET state=?, tries_in_cycle=?, cycles=?, next_attempt_at=?, invalid_reruns=?, "
                "counted_attempt_id=CASE WHEN ?=1 THEN ? ELSE counted_attempt_id END, "
                "lease_until=CASE WHEN ?='leased' THEN lease_until ELSE NULL END, updated_at=? WHERE job_id=?",
                (new_state, tries, cycles, nxt, invalid_reruns, counted, attempt_id, new_state, iso_ms(), job["job_id"]))
            con.execute("UPDATE system_state SET consecutive_transport=?, consecutive_bad_request=? WHERE system=?",
                        (cons_t, cons_b, s))
        self.ledger.settle(attempt_id, ledger_status, cost)
        if valid and self.cache_writes and (job["cache_key"] or self.cache_ns == DEBUG_NS):
            key = job["cache_key"] or f"debug:{attempt_id}"
            self.cache.put(self.cache_ns, key, request_sha256=job["request_sha256"], replicate_tag=job["replicate_tag"],
                           system=s, model_id_returned=parsed.model_id_returned,
                           api_version=json.dumps(sc.get("headers") or {}, sort_keys=True),
                           endpoint_base=cfg.endpoint_base(s), origin_run_id=self.run_id, origin_attempt_id=attempt_id,
                           raw_path=raw_rel, raw_sha256=raw_sha, response_sha256=sha256_bytes(body),
                           t_received=timings.get("t_received"), latency_ms=timings.get("latency_ms"),
                           input_tokens=parsed.input_tokens, output_tokens=parsed.output_tokens,
                           cached_tokens=parsed.cached_tokens, cost_usd=cost, parser_version_at_write=parsed.parser_version,
                           valid=1, _replace=(self.cache_mode == "refresh"))
        a = self.state.one("SELECT * FROM attempts WHERE attempt_id=?", (attempt_id,))
        self.log_call(a)
        self.logs.span(job["job_id"], "parse", t0, time.time(), attempt_id=attempt_id,
                       parser_version=a["parser_version"], p_supported=a["p_supported"], valid=valid, error_class=cls)
        self.logs.span(job["job_id"], "commit", t0, time.time(), attempt_id=attempt_id, new_state=new_state)
        self.logs.event("attempt_completed", system=s, job_id=job["job_id"], attempt_id=attempt_id, phase=job["phase"],
                        http_status=status, error_class=cls, valid=valid, latency_ms=timings.get("latency_ms"),
                        cost_usd=cost, recovered=recovered)
        t = time.time()
        self.attempt_times.setdefault(s, collections.deque(maxlen=5000)).append(t)
        if cls:
            self.errors.setdefault(s, collections.deque(maxlen=5000)).append((t, cls))
        if valid and timings.get("latency_ms") is not None:
            self.latencies.setdefault(s, collections.deque(maxlen=500)).append(timings["latency_ms"])
        if new_state == "succeeded":
            self.logs.event("job_succeeded", system=s, job_id=job["job_id"], phase=job["phase"])
            if st["check_pending"] or st["breaker_state"] == "half_open":
                was_breaker = st["breaker_state"] == "half_open"
                self.state.update_system(s, check_pending=0, breaker_state="closed", paused=0, reason=None,
                                         breaker_until=None, breaker_opened_at=None)
                if was_breaker:
                    self.logs.event("breaker_closed", system=s)
        elif new_state == "invalid_rerun":
            self.logs.event("job_invalid", level="warning", system=s, job_id=job["job_id"], reason=reason, error_class=cls)
        elif new_state == "protocol_failure":
            self.logs.event("protocol_failure", level="warning", system=s, job_id=job["job_id"], reason=reason)
        elif new_state == "retry_wait":
            self.logs.event("retry_scheduled", system=s, job_id=job["job_id"], cycles=cycles,
                            parked=cycles >= rc["max_cycles"], error_class=cls)
        elif action["action"] == "retry_now":
            self.logs.event("retry_scheduled", system=s, job_id=job["job_id"], delay_s=round(action["delay"], 3),
                            error_class=cls)
        if final_kind:
            self.mark_final(s, final_kind)
        # ---- pauses and breaker
        if pause_reason:
            self.pause(pause_targets, pause_reason, f"{cls}: {(reason or '')[:200]}")
            action = {"action": "stop"}
        elif cls == "bad_request" and cons_b >= rc["bad_request_pause_after"]:
            self.pause([s], "bad_request", f"{cons_b} bad requests in a row (likely an adapter bug)")
        if cls in TRANSPORT and not recovered:
            if st["breaker_state"] == "half_open":
                self.state.update_system(s, breaker_state="open", breaker_until=time.time() + rc["breaker_cooldown_s"])
                self.logs.event("breaker_open", level="warning", system=s, note="half-open probe failed")
                action = self._park_for_breaker(job, action)
            else:
                w = self.window_outcomes[s]
                trip = cons_t >= rc["breaker_consecutive"] or (
                    len(w) >= rc["breaker_window"] and sum(w) / len(w) > rc["breaker_fail_fraction"])
                if trip and not st["paused"]:
                    self.state.update_system(s, breaker_state="open", breaker_until=time.time() + rc["breaker_cooldown_s"],
                                             breaker_opened_at=time.time())
                    self.pause([s], "breaker", f"{cons_t} transport failures in a row / "
                                               f"{sum(w)}/{len(w)} of recent attempts failed")
                    self.logs.event("breaker_open", level="warning", system=s)
                    action = self._park_for_breaker(job, action)
        if not recovered:
            self.after_settle(vendor)
        return action

    def _park_for_breaker(self, job, action: dict) -> dict:
        if action.get("action") == "retry_now":
            with self.state.tx() as con:
                con.execute("UPDATE jobs SET state='planned', tries_in_cycle=0, lease_until=NULL WHERE job_id=?",
                            (job["job_id"],))
        return {"action": "stop"}

    # ================================================================== budget alerts + projection
    def after_settle(self, vendor: str) -> None:
        cfg = self.cfg
        scopes = [(vendor, self.ledger.spent(vendor)["committed"], cfg.vendor(vendor)["cap_usd"]),
                  ("total", self.ledger.spent()["committed"], cfg.raw["total_cap_usd"])]
        for scope, spent, cap in scopes:
            for f in cfg.raw["budget_alert_fractions"]:
                if spent >= f * cap and not self.state.one("SELECT 1 FROM budget_alerts WHERE scope=? AND fraction=?",
                                                           (scope, f)):
                    self.state.con.execute("INSERT INTO budget_alerts VALUES (?,?,?)", (scope, f, iso_ms()))
                    self.logs.event("budget_alert", level="warning", scope=scope, fraction=f, spent=spent, cap=cap)
                    self.logs.alert(f"budget:{scope}:{f}", f"spend {scope} at {spent:.4f} of {cap} USD ({int(f * 100)}%)",
                                    force=True)
        for s in cfg.systems_of_vendor(vendor):
            if s in self.completed_since_projection and self.completed_since_projection[s] >= self.r["projection_every"]:
                self.completed_since_projection[s] = 0
                self.project(vendor)

    def project(self, vendor: str) -> None:
        spent = self.ledger.spent(vendor)["committed"]
        remaining = 0.0
        for s in self.cfg.systems_of_vendor(vendor):
            if s not in self.systems:
                continue
            r = self.state.one("SELECT AVG(cost_usd) FROM attempts WHERE system=? AND source='live' AND status='done' "
                               "AND cost_status='confirmed'", (s,))
            mean = r[0]
            for j in self.state.q("SELECT cache_key, est_cost FROM jobs WHERE system=? AND state NOT IN (?,?,?)",
                                  (s, *FINAL_STATES)):
                if j["cache_key"] and self.cache_reads and self.cache.get(j["cache_key"], self.cache_ns):
                    continue
                remaining += mean if mean is not None else j["est_cost"]
        proj = spent + remaining
        cap = self.cfg.vendor(vendor)["cap_usd"]
        self.logs.event("spend_projection", vendor=vendor, spent=round(spent, 6), projected=round(proj, 6), cap=cap)
        if proj > cap:
            self.pause(self.cfg.systems_of_vendor(vendor), "projection",
                       f"projected final spend {proj:.4f} > cap {cap}; owner decides (manual 18.3)")

    # ================================================================== monitor
    def snapshot(self) -> dict:
        now = time.time()
        out = {"systems": {}, "heartbeat_age_s": 0}
        for s in self.systems:
            states = {r[0]: r[1] for r in self.state.q("SELECT state, COUNT(*) FROM jobs WHERE system=? GROUP BY state", (s,))}
            comp = self.completions[s]
            per5 = sum(1 for t, _ in comp if now - t <= 300) / 5
            per60 = sum(1 for t, _ in comp if now - t <= 3600) / 60
            lat = sorted(self.latencies[s])

            def pct(q):
                return round(lat[min(len(lat) - 1, int(q * len(lat)))], 1) if lat else None
            errs = collections.Counter(c for t, c in self.errors[s] if now - t <= 900)
            n15 = sum(1 for t in self.attempt_times[s] if now - t <= 900)
            succ = states.get("succeeded", 0)
            att = self.state.one("SELECT COUNT(*) FROM attempts WHERE system=? AND source='live'", (s,))[0]
            v = self.cfg.vendor_of(s)
            sp = self.ledger.spent(v)
            st = self.state.system_state(s)
            remaining = sum(n for k, n in states.items() if k not in FINAL_STATES)
            c = self.cache_counts[s]
            out["systems"][s] = {
                "jobs": states, "throughput_per_min_5": round(per5, 2), "throughput_per_min_60": round(per60, 2),
                "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99)},
                "errors_15m": dict(errs), "error_rate_15m": round(sum(errs.values()) / n15, 4) if n15 else 0.0,
                "attempts_per_succeeded": round(att / succ, 3) if succ else None,
                "cache": {**c, "hit_rate": round(c["hit"] / (c["hit"] + c["miss"]), 4) if c["hit"] + c["miss"] else None},
                "spend": {"vendor": v, "confirmed": round(sp["confirmed"], 6), "unconfirmed": round(sp["unconfirmed"], 6),
                          "reserved": round(sp["reserved"], 6), "cap": self.cfg.vendor(v)["cap_usd"]},
                "paused": {"paused": bool(st["paused"]), "reason": st["reason"], "since": st["since"]},
                "eta_min": round(remaining / per5, 1) if per5 > 0 else None,
                "phase": self.current_phase(s),
            }
        hb = self.state.one("SELECT at FROM heartbeat WHERE id=1")
        out["heartbeat_age_s"] = round(now - hb[0], 1) if hb else None
        return out

    def progress_lines(self, snap: dict) -> list[str]:
        lines = []
        for s, d in snap["systems"].items():
            ph = d["phase"] or "-"
            pf = self.state.one("SELECT COUNT(*), SUM(state IN ('succeeded','protocol_failure','failed')) FROM jobs "
                                "WHERE system=? AND phase=?", (s, ph))
            tot, done = pf[0] or 0, pf[1] or 0
            pctg = f"{100 * done / tot:.0f}%" if tot else "-"
            p50 = d["latency_ms"]["p50"]
            pause = f" · PAUSED({d['paused']['reason']})" if d["paused"]["paused"] else ""
            eta = f"{d['eta_min']:.0f} min" if d["eta_min"] is not None else "-"
            lines.append(f"{s} {ph} {done:,}/{tot:,} ({pctg}) · cache {d['cache']['hit']} · "
                         f"{d['throughput_per_min_5']:.0f}/min · p50 {p50 if p50 is not None else '-'} ms · "
                         f"err {100 * d['error_rate_15m']:.1f}% · ${d['spend']['confirmed'] + d['spend']['unconfirmed']:.2f}"
                         f"/${d['spend']['cap']:.0f} · ETA {eta}{pause}")
        return lines

    def runnable_count(self) -> tuple[int, int, bool]:
        """(runnable now or soon, pending-but-paused, any cooling down)"""
        now = time.time()
        pf, pa = self.phase_filter_sql()
        runnable = paused_pending = 0
        cooling = False
        for s in self.systems:
            st = self.state.system_state(s)
            n = self.state.one(
                f"SELECT COUNT(*) FROM jobs WHERE system=?{pf} AND (state IN ('planned','invalid_rerun','leased') OR "
                f"(state='retry_wait' AND cycles<?))", (s, *pa, self.r["max_cycles"]))[0]
            if st["paused"]:
                paused_pending += n
                if st["reason"] == "breaker":
                    cooling = True
            else:
                runnable += n
        return runnable, paused_pending, cooling

    def dump_state(self, why: str) -> None:
        buf = io.StringIO()
        for t in asyncio.all_tasks():
            buf.write(f"--- task {t.get_name()}\n")
            t.print_stack(file=buf)
        path = self.run_dir / f"stackdump-{int(time.time())}.txt"
        with open(path, "w") as f:
            f.write(f"# {why} at {iso_ms()}\n")
            f.write(buf.getvalue())
            f.write("\n# threads\n")
            faulthandler.dump_traceback(file=f, all_threads=True)
        leases = [dict(r) for r in self.state.q("SELECT job_id, system, phase, lease_until FROM jobs WHERE state='leased'")]
        self.logs.event("state_dump", why=why, stack_file=str(path), inflight={s: len(v) for s, v in self.inflight.items()},
                        leases=leases[:50])

    def check_phase_completion(self) -> None:
        done = set(self.state.meta("phases_completed", []))
        changed = False
        phases = self.state.q("SELECT DISTINCT phase FROM jobs")
        for (ph,) in phases:
            all_done = True
            for s in self.systems:
                left = self.state.one("SELECT COUNT(*) FROM jobs WHERE system=? AND phase=? AND state NOT IN (?,?,?)",
                                      (s, ph, *FINAL_STATES))[0]
                key = f"{s}:{ph}"
                if left == 0 and key not in done:
                    done.add(key)
                    changed = True
                    self.logs.event("phase_completed", system=s, phase=ph)
                all_done &= left == 0
            if all_done and f"*:{ph}" not in done:
                done.add(f"*:{ph}")
                changed = True
                summ = self.state.q("SELECT system, state, COUNT(*) n FROM jobs WHERE phase=? GROUP BY system, state", (ph,))
                hits = self.state.one("SELECT COUNT(*) FROM attempts WHERE phase=? AND source='cache'", (ph,))[0]
                spend = self.state.one("SELECT COALESCE(SUM(cost_usd),0) FROM attempts WHERE phase=? AND source='live'", (ph,))[0]
                text = (f"phase {ph} completed: " + ", ".join(f"{r['system']} {r['state']} {r['n']}" for r in summ)
                        + f"; cache hits {hits}; spend ${spend:.4f}")
                self.logs.event("phase_completed", phase=ph, summary=text)
                self.logs.alert(f"phase:{ph}", text, force=True)
        if changed:
            self.state.set_meta("phases_completed", sorted(done))

    async def monitor(self) -> None:
        last = {"hb": 0.0, "progress": 0.0, "metrics": 0.0, "phase": 0.0}
        first_hour: list[float] = []
        while not self.stop:
            now = time.time()
            self.process_controls()
            if now - last["hb"] >= self.r["heartbeat_s"]:
                last["hb"] = now
                self.state.con.execute("INSERT OR REPLACE INTO heartbeat VALUES (1,?,?,?,?,?)",
                                       (now, iso_ms(), self.pid, self.host, self.boot))
                if self.inflight_jobs:
                    ids = list(self.inflight_jobs)
                    self.state.con.execute(
                        f"UPDATE jobs SET lease_until=? WHERE job_id IN ({','.join('?' * len(ids))}) AND state='leased'",
                        (now + self.r["lease_s"], *ids))
            if now - last["phase"] >= 5:
                last["phase"] = now
                self.check_phase_completion()
            if now - last["metrics"] >= self.r["metrics_s"]:
                last["metrics"] = now
                snap = self.snapshot()
                self.logs.metrics(snap)
                for s, d in snap["systems"].items():
                    n15 = sum(1 for t in self.attempt_times[s] if now - t <= 900)
                    if n15 >= 20 and d["error_rate_15m"] > self.cfg.raw["alerts"]["error_rate_threshold"]:
                        self.logs.alert(f"error_rate:{s}", f"system {s} error rate {100 * d['error_rate_15m']:.1f}% "
                                        f"over 15 min: {d['errors_15m']}")
                # Drift warning: throughput under 25% of the first hour's rate for 15 minutes.
                finals = sum(1 for s in self.systems for t, _ in self.completions[s] if now - t <= 900)
                if now - self.started_at <= 3600:
                    first_hour.append(finals / 15)
                elif first_hour and finals / 15 < self.r["drift_fraction"] * (sum(first_hour) / len(first_hour)):
                    self.logs.event("throughput_drift", level="warning", per_min=finals / 15)
            if self.console and now - last["progress"] >= self.r["progress_s"]:
                last["progress"] = now
                for line in self.progress_lines(self.snapshot()):
                    print(line, file=sys.stderr, flush=True)
            runnable, paused_pending, cooling = self.runnable_count()
            busy = sum(len(v) for v in self.inflight.values())
            if runnable == 0 and busy == 0:
                if cooling or (paused_pending and not self.exit_when_blocked):
                    pass  # wait for a breaker probe, or for `probe resume`
                else:
                    self.exit_code = 2 if paused_pending else 0
                    self.stop = True
                    break
            if (runnable and not cooling and now - self.last_final_at > self.r["stall_s"]
                    and not any(self.system_paused(s) for s in self.systems)):
                due = self.state.one("SELECT COUNT(*) FROM jobs WHERE state IN ('planned','invalid_rerun','leased')")[0]
                if due:
                    self.logs.event("stall_detected", level="error", seconds=round(now - self.last_final_at))
                    self.dump_state("stall")
                    self.logs.alert("stall", f"no job reached a final state for {round(now - self.last_final_at)} s; "
                                    "restarting runner")
                    self.exit_code = 3
                    self.stop = True
                    break
            await asyncio.sleep(0.2)

    async def dispatcher(self, s: str) -> None:
        while not self.stop:
            started = False
            while not self.stop:
                job = self.lease(s)
                if job is None:
                    break
                self.inflight[s].add(job["job_id"])
                self.inflight_jobs[job["job_id"]] = s
                asyncio.create_task(self.handle(job), name=f"job-{s}-{job['job_id'][:8]}")
                started = True
            await asyncio.sleep(0.01 if started else 0.1)

    async def main(self) -> int:
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGUSR1, lambda: self.dump_state("SIGUSR1"))
        loop.add_signal_handler(signal.SIGTERM, lambda: setattr(self, "stop", True))
        loop.add_signal_handler(signal.SIGINT, lambda: setattr(self, "stop", True))
        self.client = make_client(self.cfg, concurrency=8 * len(self.systems))
        tasks = [asyncio.create_task(self.dispatcher(s), name=f"dispatch-{s}") for s in self.systems]
        mon = asyncio.create_task(self.monitor(), name="monitor")
        await mon
        self.stop = True
        for t in tasks:
            t.cancel()
        deadline = time.time() + self.r["watchdog_s"] + 5
        while any(self.inflight.values()) and time.time() < deadline:
            await asyncio.sleep(0.1)
        await self.client.aclose()
        return self.exit_code

    def run(self) -> int:
        try:
            self.check_drift()
            prev = self.state.one("SELECT at FROM heartbeat WHERE id=1")
            self.recover()
            self.logs.event("run_started", pid=self.pid, host=self.host, systems=self.systems, phases=self.phases,
                            cache_mode=self.cache_mode)
            if prev:
                self.logs.alert("runner_restarted", f"runner restarted (pid {self.pid}); resuming from the state database")
            code = asyncio.run(self.main())
            self.check_phase_completion()
            self.finalize()
            left = self.state.one("SELECT COUNT(*) FROM jobs WHERE state NOT IN (?,?,?)", FINAL_STATES)[0]
            if left == 0:
                self.logs.event("run_completed")
                self.logs.alert("run_completed", "run completed: every job is in a final state", force=True)
            if self.console:
                for line in self.progress_lines(self.snapshot()):
                    print(line, file=sys.stderr, flush=True)
            return code
        finally:
            self.logs.close()
            self.state.close()
            self.ledger.close()
            self.cache.close()
            os.close(self.lock_fd)

    def finalize(self) -> None:
        if self.stale_hits:
            by = collections.Counter((h["system"], h["origin_date"], h["origin_run_id"]) for h in self.stale_hits)
            for (s, d, r), n in sorted(by.items()):
                self.logs.deviation(f"{n} stale cache hits for system {s}, answered {d} in run {r}",
                                    "cached answers from outside the run window are reused by the probe owner's "
                                    "decision of 9 December 2026 (manual 16.5); flagged stale on each row")
            p = self.run_dir / "stale_hits.jsonl"
            with open(p, "a") as f:
                for h in self.stale_hits:
                    f.write(json.dumps(h, sort_keys=True) + "\n")
            self.stale_hits = []
