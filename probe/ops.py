"""Operator commands that read stored data: status, show, trace, replay, reparse, export,
verify, reconcile, cache maintenance, backup and provenance (manual 14.5, 16.8, 20, 21)."""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import tarfile
import time
from pathlib import Path

from .adapters import BuiltRequest, make_client, request_hash_from_archive, send
from .cache import ResponseCache
from .config import Config
from .parsers import PARSER_VERSIONS, parse_archive
from .runner.ledger import Ledger
from .runner.obs import RunLogs, verify_chain
from .runner.state import FINAL_STATES, StateDB
from .scorer.data import result_rows
from .util import fsync_write, iso_ms, read_gz_json, sha256_file

RESULT_COLUMNS = ["claim_id", "dataset", "group", "label", "length_tercile", "set", "system", "model_id", "wording",
                  "run", "phase", "p_supported", "pred_at_0.5", "correct", "latency_ms", "input_tokens", "output_tokens",
                  "cost_usd", "valid", "source", "stale", "origin_run_id", "job_id", "attempt_id", "notes"]


def run_dir(cfg: Config, run_id: str) -> Path:
    d = cfg.runs_dir / run_id
    if not d.exists():
        raise SystemExit(f"run {run_id} not found")
    return d


# --------------------------------------------------------------------------- status
def status(cfg: Config, run_id: str, check: bool = False) -> tuple[str, int]:
    d = run_dir(cfg, run_id)
    st = StateDB(d / "state.sqlite", readonly=True)
    led = Ledger(cfg.home / "ledger.sqlite")
    out = io.StringIO()
    hb = st.one("SELECT at, pid, host FROM heartbeat WHERE id=1")
    age = time.time() - hb["at"] if hb else None
    out.write(f"run {run_id}  kind={st.meta('kind')}  heartbeat "
              f"{'none' if age is None else f'{age:.0f}s ago (pid {hb[1]} on {hb[2]})'}\n")
    out.write(f"{'sys':<4}{'planned':>9}{'leased':>8}{'retry':>7}{'invalid':>8}{'ok':>7}{'proto':>7}{'failed':>7}"
              f"{'cache':>7}{'stale':>6}  paused\n")
    for s in st.meta("systems"):
        c = {r[0]: r[1] for r in st.q("SELECT state, COUNT(*) FROM jobs WHERE system=? GROUP BY state", (s,))}
        cache = st.one("SELECT COUNT(*), COALESCE(SUM(stale),0) FROM attempts WHERE system=? AND source='cache'", (s,))
        ss = st.one("SELECT paused, reason, since FROM system_state WHERE system=?", (s,))
        parked = st.one("SELECT COUNT(*) FROM jobs WHERE system=? AND state='retry_wait' AND cycles>=?",
                        (s, cfg.runner["max_cycles"]))[0]
        out.write(f"{s:<4}{c.get('planned', 0):>9}{c.get('leased', 0):>8}{c.get('retry_wait', 0):>7}"
                  f"{c.get('invalid_rerun', 0):>8}{c.get('succeeded', 0):>7}{c.get('protocol_failure', 0):>7}"
                  f"{c.get('failed', 0):>7}{cache[0]:>7}{cache[1]:>6}  "
                  f"{(ss['reason'] + ' since ' + ss['since']) if ss and ss['paused'] else '-'}"
                  f"{f'  ({parked} parked after 3 retry cycles)' if parked else ''}\n")
    out.write("spend (all runs, USD):\n")
    for v, vc in cfg.raw["vendors"].items():
        sp = led.spent(v)
        out.write(f"  {v:<9} confirmed {sp['confirmed']:.4f}  unconfirmed {sp['unconfirmed']:.4f}  "
                  f"reserved {sp['reserved']:.4f}  cap {vc['cap_usd']:.2f}  saved by cache {sp['reused_original']:.4f}\n")
    tot = led.spent()
    out.write(f"  {'total':<9} committed {tot['committed']:.4f}  cap {cfg.raw['total_cap_usd']:.2f}\n")
    mp = d / "metrics.jsonl"
    if mp.exists():
        last = mp.read_text().strip().splitlines()[-1:]
        if last:
            m = json.loads(last[0])
            out.write(f"latest metrics at {m['ts']}:\n")
            for s, x in m["systems"].items():
                out.write(f"  {s} phase={x['phase']} {x['throughput_per_min_5']}/min p50={x['latency_ms']['p50']} "
                          f"p95={x['latency_ms']['p95']} err15m={x['error_rate_15m']:.3f} ETA={x['eta_min']} min\n")
    code = 0
    if check:
        left = st.one("SELECT COUNT(*) FROM jobs WHERE state NOT IN (?,?,?)", FINAL_STATES)[0]
        if left and (age is None or age > cfg.runner["heartbeat_stale_s"]):
            out.write(f"CHECK FAILED: heartbeat {'missing' if age is None else f'{age:.0f}s old'} with {left} jobs left\n")
            logs = RunLogs(d, run_id, cfg.raw["alerts"], None, console=False)
            logs.alert("heartbeat", f"runner heartbeat {'missing' if age is None else f'{age:.0f}s old'}; "
                       "systemd will restart it")
            code = 1
    st.close()
    led.close()
    return out.getvalue(), code


def control(cfg: Config, run_id: str, action: str, systems: str, why: str) -> None:
    st = StateDB(run_dir(cfg, run_id) / "state.sqlite")
    who = os.environ.get("PROBE_OPERATOR") or os.environ.get("USER") or "unknown"
    st.con.execute("INSERT INTO control(system, action, who, why, at) VALUES (?,?,?,?,?)",
                   (systems, action, who, why, iso_ms()))
    st.close()


# --------------------------------------------------------------------------- show / trace
def find_job(cfg: Config, job_id: str, run_id: str | None = None):
    runs = [cfg.runs_dir / run_id] if run_id else sorted(cfg.runs_dir.glob("*"))
    for d in runs:
        p = d / "state.sqlite"
        if not p.exists():
            continue
        st = StateDB(p, readonly=True)
        r = st.one("SELECT * FROM jobs WHERE job_id LIKE ?", (job_id + "%",))
        if r:
            return d, st, r
        st.close()
    raise SystemExit(f"job {job_id} not found")


def show(cfg: Config, job_id: str, run_id: str | None = None, curl: bool = False) -> str:
    d, st, j = find_job(cfg, job_id, run_id)
    e = st.one("SELECT * FROM examples WHERE claim_id=?", (j["claim_id"],))
    out = io.StringIO()
    out.write(f"run {d.name}\njob {j['job_id']}  state={j['state']}  system={j['system']} phase={j['phase']} "
              f"wording={j['wording']} run={j['run']}\n")
    out.write(f"example {e['claim_id']}  part={e['part']} label={e['label']} doc_tokens={e['doc_tokens']} "
              f"claim_tokens={e['claim_tokens']} truncated={bool(e['truncated'])}\n")
    out.write(f"request_sha256 {j['request_sha256']}\ncache_key {j['cache_key']}\n")
    last = None
    for a in st.q("SELECT * FROM attempts WHERE job_id=? ORDER BY attempt_no, created_at", (j["job_id"],)):
        last = a
        out.write(f"  attempt {a['attempt_no']} {a['attempt_id'][:12]} source={a['source']} status={a['status']} "
                  f"http={a['http_status']} class={a['error_class']} valid={a['valid']} p={a['p_supported']} "
                  f"latency={a['latency_ms']}ms tokens={a['input_tokens']}/{a['output_tokens']} cost={a['cost_usd']} "
                  f"({a['cost_status']}) counted={a['counted']} stale={a['stale']} raw={a['raw_path']}"
                  f"{' reason=' + a['validity_reason'][:120] if a['validity_reason'] else ''}\n")
    if curl and last is not None and last["raw_path"]:
        arch = read_gz_json(cfg.home / last["raw_path"])
        sc = cfg.system(j["system"])
        key_env = cfg.vendor(sc["vendor"])["key_env"]
        auth = (f"-H \"x-goog-api-key: ${key_env}\"" if sc["vendor"] == "google"
                else f"-H \"Authorization: Bearer ${key_env}\"")
        body = base64.b64decode(arch["request"]["body_b64"]).decode()
        out.write(f"\ncurl -sS -X POST {shlex.quote(sc['base_url'] + sc['path'])} -H 'Content-Type: application/json' "
                  f"{auth} --data-binary {shlex.quote(body)}\n")
    st.close()
    return out.getvalue()


def trace(cfg: Config, job_id: str, run_id: str | None = None) -> str:
    d, st, j = find_job(cfg, job_id, run_id)
    st.close()
    spans = [json.loads(line) for line in open(d / "traces.jsonl") if j["job_id"] in line] if (d / "traces.jsonl").exists() else []
    spans = [s for s in spans if s["trace_id"] == j["job_id"]]
    spans.sort(key=lambda s: s["start"])
    out = io.StringIO()
    out.write(f"trace {j['job_id']} ({len(spans)} spans)\n")
    t0 = spans[0]["start"] if spans else None
    for s in spans:
        attrs = {k: v for k, v in s["attributes"].items() if v is not None}
        out.write(f"  {s['start'][11:23]}  {s['name']:<13} {s['duration_ms']:>9.1f} ms  {json.dumps(attrs, sort_keys=True)[:160]}\n")
    return out.getvalue()


# --------------------------------------------------------------------------- replay / reparse
def replay_offline(cfg: Config, job_id: str, run_id: str | None = None) -> str:
    d, st, j = find_job(cfg, job_id, run_id)
    out = io.StringIO()
    sc = cfg.system(j["system"])
    for a in st.q("SELECT * FROM attempts WHERE job_id=? AND raw_path IS NOT NULL ORDER BY attempt_no", (j["job_id"],)):
        path = cfg.home / a["raw_path"]
        if sha256_file(path) != a["raw_sha256"]:
            out.write(f"  attempt {a['attempt_no']}: ARCHIVE HASH MISMATCH\n")
            continue
        arch = read_gz_json(path)
        p = parse_archive(sc["parser"], arch, sc.get("question_name", "supported"))
        same = (p.p_supported == a["p_supported"]) or (p.p_supported is None and a["p_supported"] is None)
        out.write(f"  attempt {a['attempt_no']} ({a['source']}): stored p={a['p_supported']} ({a['parser_version']}) "
                  f"-> current p={p.p_supported} ({p.parser_version}) error={p.error_class} "
                  f"model={p.model_id_returned} tokens={p.input_tokens}/{p.output_tokens} "
                  f"{'SAME' if same else 'DIFFERENT'}; request hash ok={request_hash_from_archive(arch) == j['request_sha256']}\n")
    st.close()
    return out.getvalue()


def replay_live(cfg: Config, job_id: str, run_id: str | None = None) -> str:
    """Re-send the byte-identical archived request under a separate debug run. Goes through the
    spend gate, is logged like any call, never enters results or the results cache."""
    d, st, j = find_job(cfg, job_id, run_id)
    a = st.one("SELECT * FROM attempts WHERE job_id=? AND raw_path IS NOT NULL ORDER BY attempt_no DESC LIMIT 1",
               (j["job_id"],))
    st.close()
    if a is None:
        raise SystemExit("no archived request for this job")
    arch = read_gz_json(cfg.home / a["raw_path"])
    s = j["system"]
    vendor = cfg.vendor_of(s)
    meta = arch["request_meta"]
    body_bytes = base64.b64decode(arch["request"]["body_b64"])
    req = BuiltRequest(s, "POST", meta["path"], meta["model"], meta.get("headers") or {}, json.loads(body_bytes))
    req.body_bytes, req.request_sha256 = body_bytes, meta["request_sha256"]
    led = Ledger(cfg.home / "ledger.sqlite")
    est = j["est_cost"]
    ok, why = led.gate(vendor, est, cfg.vendor(vendor)["cap_usd"], cfg.raw["total_cap_usd"])
    if not ok:
        raise SystemExit(f"spend gate refused the live replay: {why}")
    debug_id = f"debug-replay-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    dd = cfg.runs_dir / debug_id
    dd.mkdir(parents=True)
    import uuid

    attempt_id = uuid.uuid4().hex
    led.reserve(attempt_id, debug_id, vendor, s, "replay", est)

    async def go():
        async with make_client(cfg, 2) as client:
            return await send(client, cfg, req)

    ex = asyncio.run(go())
    rec = ex.to_archive() | {"attempt_id": attempt_id, "replay_of": a["attempt_id"], "request_meta": meta, "system": s}
    from .util import write_gz_json

    write_gz_json(dd / "raw" / s / f"{attempt_id}.json.gz", rec)
    sc = cfg.system(s)
    p = parse_archive(sc["parser"], rec, sc.get("question_name", "supported"))
    from .runner.engine import compute_cost

    if ex.status and 200 <= ex.status < 300 and p.input_tokens is not None:
        led.settle(attempt_id, "confirmed", compute_cost(cfg, s, p))
    elif ex.status is None:
        led.settle(attempt_id, "unconfirmed", est)
    else:
        led.settle(attempt_id, "released", 0.0)
    logs = RunLogs(dd, debug_id, cfg.raw["alerts"], None, console=False)
    logs.event("live_replay", system=s, job_id=j["job_id"], attempt_id=attempt_id, replay_of=a["attempt_id"],
               http_status=ex.status, vendor_request_id=ex.vendor_request_id)
    led.close()
    return (f"debug run {debug_id}: http={ex.status} p={p.p_supported} (archived p={a['p_supported']}) "
            f"model={p.model_id_returned} vendor_request_id={ex.vendor_request_id} latency={ex.latency_ms}ms\n")


def reparse(cfg: Config, run_id: str, parser_version: str | None = None, set_export: bool = True) -> str:
    """Re-parse every archived response; results stored beside older parses (never overwritten)."""
    d = run_dir(cfg, run_id)
    st = StateDB(d / "state.sqlite")
    n = changed = 0
    versions = {}
    for a in st.q("SELECT attempt_id, system, raw_path, raw_sha256, p_supported FROM attempts WHERE raw_path IS NOT NULL "
                  "AND status='done'"):
        sc = cfg.system(a["system"])
        cur = PARSER_VERSIONS[sc["parser"]]
        if parser_version and parser_version not in (cur, sc["parser"]):
            continue
        versions[a["system"]] = cur
        path = cfg.home / a["raw_path"]
        if sha256_file(path) != a["raw_sha256"]:
            raise SystemExit(f"archive hash mismatch for {a['attempt_id']}")
        p = parse_archive(sc["parser"], read_gz_json(path), sc.get("question_name", "supported"))
        st.con.execute("INSERT OR REPLACE INTO parses VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (a["attempt_id"], p.parser_version, p.p_supported, p.model_id_returned, p.input_tokens,
                        p.output_tokens, p.cached_tokens, p.error_class, p.reason, json.dumps(p.flags), iso_ms()))
        n += 1
        changed += int(p.p_supported != a["p_supported"])
    if set_export and versions:
        ev = st.meta("export_parser_versions", {})
        old = dict(ev)
        ev.update(versions)
        st.set_meta("export_parser_versions", ev)
        if ev != old:
            RunLogs(d, run_id, console=False).deviation(f"export parser versions {old} -> {ev}", "offline reparse")
    st.close()
    return f"re-parsed {n} archived responses ({changed} with a different p_supported); export versions {versions}\n"


# --------------------------------------------------------------------------- export / verify
def export(cfg: Config, run_id: str) -> Path:
    d = run_dir(cfg, run_id)
    st = StateDB(d / "state.sqlite", readonly=True)
    rows = result_rows(st, cfg)
    st.close()
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(RESULT_COLUMNS)
    for r in rows:
        p = r["p_supported"]
        pred = "" if p is None else int(p >= 0.5)
        corr = "" if p is None else int(pred == r["label"])
        notes = []
        if r["missing"]:
            notes.append(r["validity_reason"])
        elif not r["valid"]:
            notes.append(f"invalid: {r['validity_reason']}")
        if r["flags"]:
            notes.append("flags=" + "+".join(r["flags"]))
        if r["paused_before"]:
            notes.append("after_pause")
        w.writerow([r["claim_id"], r["part"], r["grp"], r["label"], r["length_tercile"], r["set_name"], r["system"],
                    r["model_id"], r["wording"], r["run"], r["phase"], "" if p is None else repr(float(p)), pred, corr,
                    "" if r["latency_ms"] is None else repr(float(r["latency_ms"])),
                    "" if r["input_tokens"] is None else r["input_tokens"],
                    "" if r["output_tokens"] is None else r["output_tokens"],
                    "" if r["cost_usd"] is None else repr(float(r["cost_usd"])), r["valid"], r["source"] or "",
                    int(r["stale"] or 0), r["origin_run_id"] or "", r["job_id"], r["attempt_id"] or "", "; ".join(notes)])
    out = d / "results.csv"
    if out.exists():
        os.chmod(out, 0o644)
    fsync_write(out, buf.getvalue().encode("utf-8"), mode=0o444)
    return out


def verify(cfg: Config, run_id: str) -> tuple[bool, list[str]]:
    d = run_dir(cfg, run_id)
    st = StateDB(d / "state.sqlite", readonly=True)
    problems, notes = [], []
    msha = st.meta("manifest_sha256")
    if sha256_file(d / "run_manifest.json") != msha:
        problems.append("run_manifest.json does not match the hash recorded at planning")
    left = st.one("SELECT COUNT(*) FROM jobs WHERE state NOT IN (?,?,?)", FINAL_STATES)[0]
    if left:
        problems.append(f"{left} jobs not in a final state")
    for j in st.q("SELECT job_id, state, counted_attempt_id, request_sha256 FROM jobs WHERE state='succeeded'"):
        n = st.one("SELECT COUNT(*) FROM attempts WHERE job_id=? AND counted=1", (j["job_id"],))[0]
        if n != 1:
            problems.append(f"job {j['job_id'][:12]} has {n} counted attempts")
    ex = {r["claim_id"]: r for r in st.q("SELECT * FROM examples")}
    rm = json.loads((d / "run_manifest.json").read_text())
    man = {json.loads(line)["claim_id"]: json.loads(line) for line in open(cfg.home / rm["sample_manifest"]["path"])}
    if sha256_file(cfg.home / rm["sample_manifest"]["path"]) != rm["sample_manifest"]["sha256"]:
        problems.append("sample manifest changed since planning")
    bad_in = sum(1 for c, r in ex.items() if man.get(c, {}).get("doc_sha256") != r["doc_sha256"]
                 or man.get(c, {}).get("claim_sha256") != r["claim_sha256"])
    if bad_in:
        problems.append(f"{bad_in} examples' input hashes differ from the sample manifest")
    n_files = 0
    for a in st.q("SELECT a.*, j.request_sha256 AS job_req FROM attempts a JOIN jobs j ON j.job_id=a.job_id "
                  "WHERE a.raw_path IS NOT NULL"):
        path = cfg.home / a["raw_path"]
        n_files += 1
        if not path.exists():
            problems.append(f"archive missing: {a['raw_path']}")
            continue
        if sha256_file(path) != a["raw_sha256"]:
            problems.append(f"archive hash mismatch: {a['raw_path']}")
            continue
        if a["counted"]:
            arch = read_gz_json(path)
            if request_hash_from_archive(arch) != a["job_req"] or a["request_sha256"] != a["job_req"]:
                problems.append(f"attempt {a['attempt_id'][:12]}: request hash differs from the planned request")
            sc = cfg.system(a["system"])
            exp = sc.get("model_returned") or sc["model"]
            if a["model_id_returned"] is not None and a["model_id_returned"] != exp:
                problems.append(f"attempt {a['attempt_id'][:12]}: model {a['model_id_returned']} != pinned {exp}")
            if a["source"] == "cache":
                if not a["origin_attempt_id"]:
                    problems.append(f"cache attempt {a['attempt_id'][:12]} has no origin")
    stale = st.one("SELECT COUNT(*) FROM attempts WHERE stale=1")[0]
    if stale:
        dev = (d / "deviations.md").read_text() if (d / "deviations.md").exists() else ""
        if "stale cache hits" not in dev:
            problems.append(f"{stale} stale cache hits are not listed in deviations.md")
    ok_chain, msg = verify_chain(d / "calls.jsonl", msha)
    if not ok_chain:
        problems.append(f"calls.jsonl hash chain broken: {msg}")
    else:
        notes.append(f"calls.jsonl chain ok: {msg}")
    logged = st.one("SELECT COUNT(*) FROM attempts WHERE status IN ('done','orphaned') AND logged=0")[0]
    if logged:
        problems.append(f"{logged} attempts are not in calls.jsonl")
    st.close()
    res = d / "results.csv"
    if res.exists():
        before = sha256_file(res)
        tmp = export(cfg, run_id)
        if sha256_file(tmp) != before:
            problems.append("results.csv does not regenerate byte-identically from the database")
        else:
            notes.append("results.csv regenerates byte-identically")
    notes.append(f"{n_files} archived files checked")
    return not problems, problems + notes


# --------------------------------------------------------------------------- reconcile
def reconcile(cfg: Config, run_id: str | None, vendor_billed: dict) -> str:
    """Compare our confirmed + unconfirmed spend per vendor with the vendor's billing.
    `vendor_billed` holds the dashboard figures typed by the operator (vendor -> USD)."""
    led = Ledger(cfg.home / "ledger.sqlite")
    out = io.StringIO()
    out.write("vendor     ours(conf+unconf)   vendor billed   gap\n")
    rows = []
    for v in cfg.raw["vendors"]:
        sp = led.spent(v)
        ours = sp["confirmed"] + sp["unconfirmed"]
        billed = vendor_billed.get(v)
        gap = None if billed is None else (ours - billed) / billed if billed else None
        flag = "  INVESTIGATE (>5%)" if gap is not None and abs(gap) > 0.05 else ""
        out.write(f"{v:<10} {ours:>17.4f}   {'' if billed is None else f'{billed:.4f}':>13}   "
                  f"{'' if gap is None else f'{100 * gap:+.1f}%'}{flag}\n")
        rows.append({"vendor": v, "ours": ours, "billed": billed, "gap": gap, "at": iso_ms()})
    out.write("\nby day (UTC):\n")
    for v, day, status_, amt in led.by_vendor_day():
        out.write(f"  {v:<10} {day} {status_:<12} {amt:.4f}\n")
    if run_id:
        p = run_dir(cfg, run_id) / "reconciliation.jsonl"
        with open(p, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    led.close()
    return out.getvalue()


# --------------------------------------------------------------------------- cache maintenance
def cache_stats(cfg: Config) -> str:
    c = ResponseCache(cfg.cache_dir / "responses.sqlite")
    out = io.StringIO()
    out.write("namespace  system  entries  invalidated  original cost USD\n")
    for r in c.stats():
        out.write(f"{r['namespace']:<10} {r['system']:<7} {r['n']:>7} {r['inval']:>12} {r['cost'] or 0:>18.4f}\n")
    led = Ledger(cfg.home / "ledger.sqlite")
    sp = led.spent()
    out.write(f"USD saved by cache hits across all runs: {sp['reused_original']:.4f}\n")
    for d in sorted(cfg.runs_dir.glob("*")):
        if (d / "state.sqlite").exists():
            st = StateDB(d / "state.sqlite", readonly=True)
            n = st.one("SELECT COUNT(*), COALESCE(SUM(stale),0) FROM attempts WHERE source='cache'")
            live = st.one("SELECT COUNT(*) FROM attempts WHERE source='live'")[0]
            out.write(f"  run {d.name}: cache hits {n[0]} (stale {n[1]}), live attempts {live}\n")
            st.close()
    c.close()
    led.close()
    return out.getvalue()


def cache_verify(cfg: Config) -> tuple[bool, str]:
    c = ResponseCache(cfg.cache_dir / "responses.sqlite")
    bad = []
    n = 0
    for e in c.all():
        n += 1
        p = cfg.home / e["raw_path"]
        if not p.exists():
            bad.append(f"orphaned entry (archive missing): {e['cache_key'][:12]} {e['raw_path']}")
        elif sha256_file(p) != e["raw_sha256"]:
            bad.append(f"hash mismatch: {e['cache_key'][:12]} {e['raw_path']}")
    c.close()
    return not bad, f"{n} entries checked\n" + "\n".join(bad)


def cache_invalidate(cfg: Config, system: str | None, after: str | None, reason: str) -> str:
    c = ResponseCache(cfg.cache_dir / "responses.sqlite")
    n = c.invalidate(system, after, reason)
    c.close()
    return f"invalidated {n} entries (system={system} after={after}): {reason}\n"


# --------------------------------------------------------------------------- backup + archive
def sqlite_backup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    s = sqlite3.connect(src)
    d = sqlite3.connect(dst)
    with d:
        s.backup(d)
    s.close()
    d.close()


def backup(cfg: Config, run_id: str, dest: Path | None = None) -> str:
    """Snapshot the run directory and the shared cache/ledger with SQLite's online backup, write the
    calls.jsonl head hash as an anchor, then run backup.sync_command if configured."""
    d = run_dir(cfg, run_id)
    dest = dest or (cfg.home / "backups" / run_id)
    dest.mkdir(parents=True, exist_ok=True)
    sqlite_backup(d / "state.sqlite", dest / "state.sqlite")
    sqlite_backup(cfg.cache_dir / "responses.sqlite", dest / "cache" / "responses.sqlite")
    if (cfg.cache_dir / "tokens.sqlite").exists():
        sqlite_backup(cfg.cache_dir / "tokens.sqlite", dest / "cache" / "tokens.sqlite")
    sqlite_backup(cfg.home / "ledger.sqlite", dest / "ledger.sqlite")
    for f in d.iterdir():
        if f.is_file() and not f.name.startswith("state.sqlite") and f.name != ".lock":
            shutil.copy2(f, dest / f.name)
    raw_dst = dest / "raw"
    for f in (d / "raw").rglob("*.json.gz"):
        t = raw_dst / f.relative_to(d / "raw")
        if not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
    head = None
    if (d / "calls.jsonl").exists():
        lines = (d / "calls.jsonl").read_bytes().rstrip(b"\n").split(b"\n")
        from .util import sha256_bytes

        head = sha256_bytes(lines[-1]) if lines else None
    anchor = {"at": iso_ms(), "run_id": run_id, "calls_head_sha256": head}
    (dest / "anchors").mkdir(exist_ok=True)
    (dest / "anchors" / f"{int(time.time())}.json").write_text(json.dumps(anchor))
    cmd = cfg.raw["backup"].get("sync_command")
    msg = f"snapshot written to {dest} (calls head {head})\n"
    if cmd:
        r = subprocess.run(cmd.format(src=shlex.quote(str(dest))), shell=True, capture_output=True, text=True)
        msg += f"sync: exit {r.returncode} {r.stderr[-500:]}\n"
        if r.returncode != 0:
            RunLogs(d, run_id, cfg.raw["alerts"], None, console=False).alert("backup_failed", f"backup sync failed: {r.stderr[-300:]}")
    return msg


def final_archive(cfg: Config, run_id: str) -> Path:
    d = run_dir(cfg, run_id)
    rm = json.loads((d / "run_manifest.json").read_text())
    out = cfg.home / "archives" / f"{run_id}.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = cfg.home / "archives" / f"{run_id}-snapshot"
    backup(cfg, run_id, snap)
    extras = [cfg.home / rm["sample_manifest"]["path"], cfg.path.parent / cfg.raw["paths"]["price_table"],
              cfg.home / "integration_log.yaml", cfg.path, cfg.path.parent / cfg.raw["paths"]["prompts"],
              cfg.path.parent / cfg.raw["paths"]["error_map"]]
    for e in extras:
        if e.exists():
            shutil.copy2(e, snap / e.name)
    sums = []
    for f in sorted(snap.rglob("*")):
        if f.is_file() and f.name != "SHA256SUMS":
            sums.append(f"{sha256_file(f)}  {f.relative_to(snap)}")
    (snap / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    with tarfile.open(out, "w:gz") as tf:
        tf.add(snap, arcname=run_id)
    return out


def provenance(cfg: Config, run_id: str) -> Path:
    """W3C-PROV-like lineage: results -> attempts -> raw archive -> jobs -> sample manifest -> dataset."""
    d = run_dir(cfg, run_id)
    rm = json.loads((d / "run_manifest.json").read_text())
    st = StateDB(d / "state.sqlite", readonly=True)
    stages = []
    if (cfg.home / "pipeline.sqlite").exists():
        from .pipeline import StageStore

        stages += StageStore(cfg.home / "pipeline.sqlite").records()
    try:
        stages += [dict(r) for r in st.q("SELECT name, code_version, inputs_hash, outputs_json FROM stages")]
    except sqlite3.OperationalError:
        pass
    origins = [r[0] for r in st.q("SELECT DISTINCT origin_run_id FROM attempts WHERE source='cache'")]
    doc = {
        "prefix": {"probe": "urn:grounding-probe:"},
        "entity": {
            "dataset": {"name": rm["dataset"]["name"], "revision": rm["dataset"]["revision"]},
            "sample_manifest": rm["sample_manifest"],
            "config": rm["config"], "prompts": rm["prompts"], "price_table": rm["price_table"],
            "run_manifest": {"sha256": sha256_file(d / "run_manifest.json")},
            "raw_archive": {"files": st.one("SELECT COUNT(*) FROM attempts WHERE raw_path IS NOT NULL")[0]},
            "results_csv": {"sha256": sha256_file(d / "results.csv")} if (d / "results.csv").exists() else None,
            "scores": {"sha256": sha256_file(d / "scores" / "scores.json")} if (d / "scores" / "scores.json").exists() else None,
        },
        "activity": {"stages": stages},
        "agent": {"operator": rm["operator"], "repository_commit": rm["repository"]["commit"]},
        "wasDerivedFrom": [["results_csv", "raw_archive"], ["raw_archive", "jobs"], ["jobs", "sample_manifest"],
                           ["sample_manifest", "dataset"], ["scores", "results_csv"]],
        "chain": "results.csv row -> attempt (live or cache, origin_attempt_id) -> raw/<system>/<attempt>.json.gz "
                 "(raw_sha256) -> job (request_sha256) -> sample manifest row (doc_sha256, claim_sha256) -> dataset revision",
        "cached_answers_reused_from_runs": origins,
        "parser_versions": st.meta("export_parser_versions"),
    }
    st.close()
    p = d / "provenance.json"
    p.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str))
    return p
