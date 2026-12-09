"""Harness tests against the mock vendor (manual 22). No paid calls."""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import PARTS, REPO, SMALL, make_dataset, probe, write_config

ONLY_MAIN = {"phases": [{"name": "main", "concurrency": 4}]}


def setup(home: Path, overrides: dict | None = None, systems: str | None = None, run_id: str = "r1",
          extra_plan=()) -> Path:
    o = json.loads(json.dumps(SMALL))
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(o.get(k), dict):
            o[k].update(v)
        else:
            o[k] = v
    cfg = write_config(home, o)
    probe(cfg, "sample")
    args = ["plan", "--allow-dirty", "--run-id", run_id, *extra_plan]
    if systems:
        args += ["--systems", systems]
    probe(cfg, *args)
    return cfg


def run(cfg, run_id="r1", *extra, check=True):
    return probe(cfg, "run", "--run-id", run_id, "--allow-dirty", "--exit-when-blocked", "--quiet", *extra, check=check)


def db(home, run_id="r1"):
    con = sqlite3.connect(home / "runs" / run_id / "state.sqlite")
    con.row_factory = sqlite3.Row
    return con


def results(home, run_id):
    with open(home / "runs" / run_id / "results.csv") as f:
        return list(csv.DictReader(f))


def assert_exactly_once(con):
    bad = con.execute("SELECT j.job_id FROM jobs j WHERE j.state='succeeded' AND "
                      "(SELECT COUNT(*) FROM attempts a WHERE a.job_id=j.job_id AND a.counted=1) != 1").fetchall()
    assert not bad
    # nothing is ever sent for a job after its counted attempt
    late = con.execute("SELECT COUNT(*) FROM attempts a JOIN jobs j ON j.job_id=a.job_id JOIN attempts c "
                       "ON c.attempt_id=j.counted_attempt_id WHERE a.created_at > c.created_at").fetchone()[0]
    assert late == 0


# --------------------------------------------------------------------------- sampler determinism
def test_sampler_deterministic(tmp_path):
    out = []
    for name in ("h1", "h2"):
        h = tmp_path / name
        make_dataset(h / "data" / "raw")
        cfg = write_config(h, SMALL)
        probe(cfg, "sample")
        out.append((h / "data/sample/manifest-20261204-synthetic.jsonl").read_bytes())
    assert out[0] == out[1]
    # second call is a no-op (idempotent stages)
    r = probe(cfg, "sample")
    assert "stage_skipped: {'stage': 'sample'}" in r.stdout


# --------------------------------------------------------------------------- fault injection
def test_fault_injection_classes(home, mock):
    cfg = setup(home, ONLY_MAIN)
    mock.set_faults([
        {"path": "/v1/systemone", "kind": "429", "every": 3, "retry_after": 0},
        {"path": "/v1beta/decisions", "kind": "500", "every": 4},
        {"path": "/v1/decisions", "kind": "slow", "seconds": 2.5, "every": 9},
        {"path": "/v1/chat/completions", "model": "gpt-6-luna", "kind": "hang", "seconds": 10, "every": 11},
        {"path": "/v1/chat/completions", "model": "gpt-6.1-sol", "kind": "malformed", "every": 6},
    ])
    run(cfg)
    con = db(home)
    cls = {(r[0], r[1]) for r in con.execute("SELECT system, error_class FROM attempts WHERE error_class IS NOT NULL")}
    assert ("A", "rate_limited") in cls
    assert ("B", "server") in cls
    assert ("C", "timeout") in cls
    assert ("D", "timeout") in cls
    assert ("E", "invalid_output") in cls
    states = dict(con.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state").fetchall())
    assert states.get("succeeded", 0) + states.get("protocol_failure", 0) == sum(states.values())
    # invalid outputs got exactly one rerun
    reruns = con.execute("SELECT MAX(invalid_reruns) FROM jobs").fetchone()[0]
    assert reruns == 1
    assert_exactly_once(con)
    assert probe(cfg, "verify", "--run-id", "r1", check=False).returncode in (0, 1)


def test_model_change_pauses_only_that_system(home, mock):
    cfg = setup(home, ONLY_MAIN)
    mock.set_faults([{"path": "/v1/decisions", "kind": "wrong_model", "after": 20, "until": 1}])
    r = run(cfg, check=False)
    assert r.returncode == 2  # blocked: C paused
    con = db(home)
    st = con.execute("SELECT paused, reason FROM system_state WHERE system='C'").fetchone()
    assert st["paused"] == 1 and st["reason"] == "model_changed"
    left = dict(con.execute("SELECT system, SUM(state!='succeeded') FROM jobs GROUP BY system").fetchall())
    assert left["A"] == left["B"] == left["D"] == left["E"] == 0 and left["C"] > 0
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE error_class='model_changed'").fetchone()[0] == 1


def test_breaker_opens_and_closes(home, mock):
    cfg = setup(home, ONLY_MAIN, systems="A")
    mock.set_faults([{"path": "/v1/systemone", "kind": "500", "until": 14}])
    run(cfg)
    ev = (home / "runs/r1/events.jsonl").read_text()
    assert '"breaker_open"' in ev and '"breaker_closed"' in ev
    con = db(home)
    assert con.execute("SELECT COUNT(*) FROM jobs WHERE state!='succeeded'").fetchone()[0] == 0


# --------------------------------------------------------------------------- quota stop
def test_quota_stop_and_resume(home, mock):
    cfg = setup(home, ONLY_MAIN)
    mock.set_faults([{"path": "/v1/systemone", "kind": "quota", "after": 30}])
    r = run(cfg, check=False)
    assert r.returncode == 2
    con = db(home)
    st = con.execute("SELECT paused, reason FROM system_state WHERE system='A'").fetchone()
    assert st["paused"] == 1 and st["reason"] == "quota_exhausted"
    others = con.execute("SELECT COUNT(*) FROM jobs WHERE system!='A' AND state!='succeeded'").fetchone()[0]
    assert others == 0
    done_before = {r[0] for r in con.execute("SELECT job_id FROM jobs WHERE state='succeeded'")}
    con.close()
    mock.set_faults([])
    probe(cfg, "resume", "--run-id", "r1", "--system", "A", "--why", "topped up; new key alias typesafe-probe-2")
    run(cfg)
    con = db(home)
    assert con.execute("SELECT COUNT(*) FROM jobs WHERE state!='succeeded'").fetchone()[0] == 0
    assert_exactly_once(con)
    # no succeeded job was re-sent: billed mock calls for A == A's live 2xx attempts
    billed_a = sum(1 for b in mock.billed() if b["path"] == "/v1/systemone")
    live_a = con.execute("SELECT COUNT(*) FROM attempts WHERE system='A' AND source='live' AND http_status=200").fetchone()[0]
    assert billed_a == live_a
    for jid in done_before:
        assert con.execute("SELECT COUNT(*) FROM attempts WHERE job_id=?", (jid,)).fetchone()[0] == 1
    dev = (home / "runs/r1/deviations.md").read_text()
    assert "quota_exhausted" in dev and "resumed" in dev


# --------------------------------------------------------------------------- crash test
def test_crash_kill9_three_times(home, mock):
    o = {"dataset": {"parts": {p: {"test_k": 60, "threshold_k": 30} for p in PARTS}}, **ONLY_MAIN}
    cfg = setup(home, o, systems="A")
    os.environ["MOCK_LATENCY_MS"] = "0"
    con = db(home)
    n_jobs = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    con.close()
    assert n_jobs >= 950
    # slow the mock a little so kills land with requests in flight
    mock.set_faults([{"path": "/v1/systemone", "kind": "slow", "seconds": 0.02}])
    rng = random.Random(3)
    env = {**os.environ}
    for i in range(3):
        p = subprocess.Popen([sys.executable, "-m", "probe.cli", "--config", str(cfg), "run", "--run-id", "r1",
                              "--allow-dirty", "--quiet"], cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.5 + rng.random() * 2)
        p.send_signal(signal.SIGKILL)
        p.wait()
    run(cfg)
    con = db(home)
    assert con.execute("SELECT COUNT(*) FROM jobs WHERE state!='succeeded'").fetchone()[0] == 0
    assert_exactly_once(con)
    orphans = con.execute("SELECT COUNT(*) FROM attempts WHERE status='orphaned'").fetchone()[0]
    billed = len(mock.billed())
    assert billed <= n_jobs + 3 * 4, (billed, n_jobs)
    assert orphans <= 3 * 4
    probe(cfg, "export", "--run-id", "r1")
    # identical results to an uninterrupted run (cache off, so every request is sent again)
    probe(cfg, "plan", "--allow-dirty", "--run-id", "r2", "--systems", "A", "--cache", "off")
    run(cfg, "r2")
    probe(cfg, "export", "--run-id", "r2")
    a = {(r["claim_id"], r["system"]): r["p_supported"] for r in results(home, "r1")}
    b = {(r["claim_id"], r["system"]): r["p_supported"] for r in results(home, "r2")}
    assert a == b
    assert probe(cfg, "verify", "--run-id", "r1").returncode == 0


# --------------------------------------------------------------------------- budget
def test_budget_cap_pauses_before_crossing_and_resumes(home, mock):
    cfg = setup(home, {**ONLY_MAIN, "vendors": {"typesafe": {"cap_usd": 0.0003}}}, systems="A")
    r = run(cfg, check=False)
    assert r.returncode == 2
    con = db(home)
    st = con.execute("SELECT paused, reason FROM system_state WHERE system='A'").fetchone()
    assert st["reason"] == "harness_budget"
    led = sqlite3.connect(home / "ledger.sqlite")
    spent = led.execute("SELECT SUM(amount) FROM ledger WHERE vendor='typesafe' AND status IN ('confirmed','unconfirmed','reserved')").fetchone()[0]
    assert spent <= 0.0003 + 1e-12
    con.close()
    # raise the cap (a non-request config change: allowed, recorded as a deviation)
    write_config(home, {**json.loads(json.dumps(SMALL)), **ONLY_MAIN, "vendors": {"typesafe": {"cap_usd": 2.0}}})
    probe(cfg, "resume", "--run-id", "r1", "--system", "A", "--why", "cap raised")
    run(cfg)
    con = db(home)
    assert con.execute("SELECT COUNT(*) FROM jobs WHERE state!='succeeded'").fetchone()[0] == 0
    assert "config hash changed" in (home / "runs/r1/deviations.md").read_text()


# --------------------------------------------------------------------------- drift
def test_drift_prompt_change_refuses_resume(home, mock):
    shutil.copy(REPO / "prompts.yaml", home / "prompts.yaml")
    cfg = setup(home, ONLY_MAIN, systems="A")
    import yaml

    c = yaml.safe_load(cfg.read_text())
    c["paths"]["prompts"] = str(home / "prompts.yaml")
    cfg.write_text(yaml.safe_dump(c))
    shutil.rmtree(home / "runs")
    probe(cfg, "plan", "--allow-dirty", "--run-id", "r1", "--systems", "A")
    p = home / "prompts.yaml"
    p.write_text(p.read_text().replace("answer no.", "answer no!"))
    r = run(cfg, check=False)
    assert r.returncode != 0 and "refusing to resume" in (r.stderr + r.stdout)
    assert not mock.billed()


# --------------------------------------------------------------------------- cache
def test_cache_reuse_after_losing_state(home, mock):
    cfg = setup(home)
    run(cfg)
    probe(cfg, "export", "--run-id", "r1")
    start = json.loads((home / "runs/r1/run_manifest.json").read_text())["run_window"]["start"]
    first = results(home, "r1")
    n_billed = len(mock.billed())
    (home / "runs/r1/state.sqlite").unlink()
    probe(cfg, "plan", "--allow-dirty", "--run-id", "r2", "--window-start", start)
    run(cfg, "r2")
    probe(cfg, "export", "--run-id", "r2")
    new_calls = mock.billed()[n_billed:]
    warmups = sum(1 for _ in new_calls)
    con = db(home, "r2")
    n_warm = con.execute("SELECT COUNT(*) FROM jobs WHERE phase='warmup'").fetchone()[0]
    assert warmups == n_warm  # only warm-up reaches the mock: it is never cached
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE source='live' AND phase!='warmup'").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE stale=1").fetchone()[0] == 0
    key = lambda r: (r["claim_id"], r["system"], r["wording"], r["run"], r["phase"])  # noqa: E731
    a = {key(r): (r["p_supported"], r["latency_ms"], r["cost_usd"]) for r in first}
    b = {key(r): (r["p_supported"], r["latency_ms"], r["cost_usd"]) for r in results(home, "r2")}
    assert a == b
    assert all(r["source"] == "cache" and r["origin_run_id"] == "r1" for r in results(home, "r2"))
    # spend: cache hits add nothing
    led = sqlite3.connect(home / "ledger.sqlite")
    assert led.execute("SELECT COALESCE(SUM(amount),0) FROM ledger WHERE run_id='r2' AND status='reused'").fetchone()[0] == 0
    assert probe(cfg, "verify", "--run-id", "r2").returncode == 0


def test_cache_replicates_are_live(home, mock):
    cfg = setup(home)
    run(cfg)
    con = db(home)
    srcs = {r[0] for r in con.execute("SELECT source FROM attempts WHERE phase IN ('consistency','latency')")}
    assert srcs == {"live"}


def test_cache_safety_refuses_bad_hits(home, mock):
    cfg = setup(home, ONLY_MAIN, systems="A,C")
    run(cfg)
    cache = sqlite3.connect(home / "cache/responses.sqlite")
    rows = cache.execute("SELECT cache_key, raw_path FROM responses WHERE system='A' LIMIT 1").fetchall()
    corrupt = home / rows[0][1]
    os.chmod(corrupt, 0o644)
    corrupt.write_bytes(b"corrupted")
    k2 = cache.execute("SELECT cache_key FROM responses WHERE system='C' LIMIT 1").fetchone()[0]
    cache.execute("UPDATE responses SET model_id_returned='gpt-6-luna-2027-01-01' WHERE cache_key=?", (k2,))
    cache.commit()
    start = json.loads((home / "runs/r1/run_manifest.json").read_text())["run_window"]["start"]
    probe(cfg, "plan", "--allow-dirty", "--run-id", "r2", "--systems", "A,C", "--window-start", start)
    run(cfg, "r2")
    con = db(home, "r2")
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE source='live'").fetchone()[0] == 2
    ev = (home / "runs/r2/events.jsonl").read_text()
    assert ev.count('"cache_refused"') == 2


def test_stale_hit_flagged_and_listed(home, mock):
    cfg = setup(home, ONLY_MAIN, systems="A")
    run(cfg)
    cache = sqlite3.connect(home / "cache/responses.sqlite")
    cache.execute("UPDATE responses SET t_received='2026-01-01T00:00:00.000Z' WHERE rowid=(SELECT MIN(rowid) FROM responses)")
    cache.commit()
    start = json.loads((home / "runs/r1/run_manifest.json").read_text())["run_window"]["start"]
    probe(cfg, "plan", "--allow-dirty", "--run-id", "r2", "--systems", "A", "--window-start", start)
    run(cfg, "r2")
    con = db(home, "r2")
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE stale=1").fetchone()[0] == 1
    dev = (home / "runs/r2/deviations.md").read_text()
    assert "1 stale cache hits for system A, answered 2026-01-01" in dev
    probe(cfg, "export", "--run-id", "r2")
    assert sum(1 for r in results(home, "r2") if r["stale"] == "1") == 1
    assert probe(cfg, "verify", "--run-id", "r2").returncode == 0


# --------------------------------------------------------------------------- stages, audit, observability
def test_idempotent_stages_and_audit(home, mock):
    cfg = setup(home)
    run(cfg)
    r1 = probe(cfg, "pipeline", "--run-id", "r1")
    assert r1.stdout.count("stage_completed") == 3
    r2 = probe(cfg, "pipeline", "--run-id", "r1")
    assert r2.stdout.count("stage_skipped") == 3
    r3 = probe(cfg, "pipeline", "--run-id", "r1", "--scorer-version", "scorer-v1.1")
    assert "{'stage': 'export'}" in r3.stdout and "stage_skipped" in r3.stdout
    assert "'stage': 'score'" in r3.stdout and "'stage': 'report'" in r3.stdout and r3.stdout.count("stage_completed") == 2
    assert (home / "runs/r1/report/results.md").exists() and (home / "runs/r1/provenance.json").exists()
    assert len(list((home / "runs/r1/report").glob("*.png"))) == 6
    assert probe(cfg, "verify", "--run-id", "r1").returncode == 0
    calls = home / "runs/r1/calls.jsonl"
    lines = calls.read_text().splitlines()
    lines[5] = lines[5].replace('"valid":1', '"valid":0')
    calls.write_text("\n".join(lines) + "\n")
    r = probe(cfg, "verify", "--run-id", "r1", check=False)
    assert r.returncode == 1 and "hash chain broken" in r.stdout


def test_observability_spans_metrics_alerts(home, mock):
    cfg = setup(home, ONLY_MAIN, systems="A,E")
    mock.set_faults([{"path": "/v1/chat/completions", "kind": "500", "every": 5},
                     {"path": "/v1/systemone", "kind": "429", "every": 7}])
    run(cfg)
    con = db(home)
    live = [r[0] for r in con.execute("SELECT attempt_id FROM attempts WHERE source='live'")]
    spans = [json.loads(x) for x in (home / "runs/r1/traces.jsonl").read_text().splitlines()]
    names_by = {}
    for s in spans:
        a = s["attributes"].get("attempt_id")
        if a:
            names_by.setdefault(a, set()).add(s["name"])
    for a in live:
        assert {"lease", "send", "archive", "parse", "commit"} <= names_by.get(a, set()), a
    assert any(s["name"] == "backoff" for s in spans)
    assert (home / "runs/r1/metrics.jsonl").read_text().strip()
    alerts = (home / "runs/r1/alerts.jsonl").read_text()
    assert "phase main completed" in alerts and "run completed" in alerts
    ev = [json.loads(x) for x in (home / "runs/r1/events.jsonl").read_text().splitlines()]
    assert not any("doc" in e["fields"] or "claim" in e["fields"] for e in ev)
    assert "test-key-not-real" not in (home / "runs/r1/events.jsonl").read_text()
    raw = next((home / "runs/r1/raw/A").glob("*.json.gz"))
    import gzip

    assert b"test-key-not-real" not in gzip.decompress(raw.read_bytes())
    out = probe(cfg, "trace", live[0][:12] and con.execute("SELECT job_id FROM attempts WHERE attempt_id=?", (live[0],)).fetchone()[0],
                "--run-id", "r1").stdout
    assert "send" in out
    show = probe(cfg, "show", con.execute("SELECT job_id FROM jobs LIMIT 1").fetchone()[0], "--run-id", "r1", "--curl").stdout
    assert "curl" in show and "$JEV_API_KEY" in show and "test-key-not-real" not in show
    assert "SAME" in probe(cfg, "replay", con.execute("SELECT job_id FROM jobs LIMIT 1").fetchone()[0], "--run-id", "r1",
                           "--offline").stdout


# --------------------------------------------------------------------------- smoke run never feeds results
def test_smoke_run_uses_debug_namespace(home, mock):
    cfg = setup(home, ONLY_MAIN, systems="A", run_id="r0")
    probe(cfg, "plan", "--allow-dirty", "--kind", "smoke", "--run-id", "smoke1")
    run(cfg, "smoke1")
    cache = sqlite3.connect(home / "cache/responses.sqlite")
    ns = {r[0] for r in cache.execute("SELECT DISTINCT namespace FROM responses")}
    assert ns == {"debug"}
    run(cfg, "r0")
    con = db(home, "r0")
    assert con.execute("SELECT COUNT(*) FROM attempts WHERE source='cache'").fetchone()[0] == 0


# --------------------------------------------------------------------------- full dry run
@pytest.mark.slow
def test_full_plan_dry_run_against_mock(tmp_path, mock):
    home = tmp_path / "full"
    make_dataset(home / "data" / "raw", n_test=300, n_dev=110)
    cfg = write_config(home, {"runner": {"metrics_s": 5}})
    probe(cfg, "sample")
    probe(cfg, "plan", "--allow-dirty", "--run-id", "full")
    con = db(home, "full")
    per = dict(con.execute("SELECT phase, COUNT(*)/5 FROM jobs GROUP BY phase").fetchall())
    assert per == {"warmup": 20, "main": 4000, "latency": 200, "consistency": 400, "wording": 200}
    con.close()
    t0 = time.time()
    run(cfg, "full")
    con = db(home, "full")
    assert con.execute("SELECT COUNT(*) FROM jobs WHERE state!='succeeded'").fetchone()[0] == 0
    # phase order per system: every main job finished before that system's first latency job was sent
    for s in "ABCDE":
        last_main = con.execute("SELECT MAX(t_received) FROM attempts WHERE system=? AND phase='main'", (s,)).fetchone()[0]
        first_lat = con.execute("SELECT MIN(t_sent) FROM attempts WHERE system=? AND phase='latency'", (s,)).fetchone()[0]
        assert last_main <= first_lat
    print(f"24,100 jobs in {time.time() - t0:.0f} s")
    assert probe(cfg, "verify", "--run-id", "full").returncode != 2


# --------------------------------------------------------------------------- fallback API key
def test_quota_switches_to_fallback_key(home, mock, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key-one-not-real")
    monkeypatch.setenv("OPENAI_API_KEY_2", "key-two-not-real")
    cfg = setup(home, ONLY_MAIN)
    mock.set_faults([{"path": "/v1/", "auth": "key-one", "kind": "quota", "after": 10}])
    run(cfg)  # finishes without pausing
    con = db(home)
    assert con.execute("SELECT COUNT(*) FROM jobs WHERE state!='succeeded'").fetchone()[0] == 0
    assert_exactly_once(con)
    st = con.execute("SELECT COUNT(*) FROM system_state WHERE paused_ever=1").fetchone()[0]
    assert st == 0
    aliases = {r[0] for r in con.execute("SELECT DISTINCT key_alias FROM attempts WHERE system IN ('C','D','E')")}
    assert aliases == {"openai-probe-1", "openai-probe-2"}
    # every quota failure was on the first key; nothing failed on the second
    bad = con.execute("SELECT DISTINCT key_alias FROM attempts WHERE error_class='quota_exhausted'").fetchall()
    assert [r[0] for r in bad] == ["openai-probe-1"]
    events = [json.loads(l) for l in (home / "runs/r1/events.jsonl").read_text().splitlines()]
    sw = [e for e in events if e.get("event") == "key_switched"]
    assert len(sw) == 1 and sw[0]["fields"]["to_alias"] == "openai-probe-2"
    assert "fallback key openai-probe-2" in (home / "runs/r1/deviations.md").read_text()
