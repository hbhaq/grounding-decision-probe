"""probe: command-line interface (manual 14.5)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .config import load_config


def _cfg(a):
    return load_config(a.config)


def cmd_doctor(a):
    cfg = _cfg(a)
    from .runner.plan import git_info

    ok = True

    def line(good, msg):
        nonlocal ok
        ok &= bool(good)
        print(f"[{'ok' if good else 'MISSING'}] {msg}")

    gi = git_info()
    line(gi["commit"], f"repository commit {gi['commit']}")
    line(not gi["dirty"], "working tree clean" if not gi["dirty"] else f"uncommitted changes: {gi['dirty_files'][:5]}")
    for v, vc in cfg.raw["vendors"].items():
        line(bool(os.environ.get(vc["key_env"])), f"{vc['key_env']} present (alias {vc['key_alias']}); value never printed")
        for fk in vc.get("fallback_keys") or []:
            print(f"[{'ok' if os.environ.get(fk['key_env']) else 'info'}] fallback {fk['key_env']} "
                  f"{'present' if os.environ.get(fk['key_env']) else 'not set (optional)'} (alias {fk['key_alias']})")
    line(bool(os.environ.get(cfg.raw["alerts"]["webhook_env"])), f"{cfg.raw['alerts']['webhook_env']} set")
    line(bool(cfg.raw["dataset"].get("revision")), "dataset.revision pinned in probe.yaml")
    line(bool(os.environ.get("HF_TOKEN")) or (cfg.data_dir / "raw").exists(), "HF_TOKEN set (gated dataset) or data/raw present")
    du = shutil.disk_usage(cfg.home)
    line(du.free > 5e9, f"disk free {du.free / 1e9:.1f} GB")
    try:
        import subprocess

        r = subprocess.run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"], capture_output=True, text=True, timeout=5)
        line(r.stdout.strip() == "yes", f"clock NTP-synchronised ({r.stdout.strip() or 'unknown'})")
    except Exception:
        line(False, "clock sync could not be checked (timedatectl missing)")
    line(bool(cfg.raw["backup"].get("sync_command")), "backup.sync_command configured (bucket)")
    line(not os.environ.get("PROBE_ENDPOINT_OVERRIDE"), "PROBE_ENDPOINT_OVERRIDE not set (only for mock tests)")
    line(bool(os.environ.get("PROBE_IMAGE_DIGEST")), "PROBE_IMAGE_DIGEST set (container digest for the run manifest)")
    for s, sc in cfg.systems.items():
        print(f"      system {s}: {sc['model']} at {sc['base_url']}{sc['path']}")
    return 0 if ok else 1


def cmd_sample(a):
    cfg = _cfg(a)
    from .runner.obs import RunLogs  # noqa: F401
    from .sampler.sample import run_sampler

    events = []
    p = run_sampler(cfg, force=a.force, on_event=lambda e, f: events.append((e, f)))
    for e, f in events:
        print(f"{e}: {f}")
    rep = json.loads(p.with_suffix(".report.json").read_text())
    print(f"manifest {p}\n  test {rep['n_test']}, threshold {rep['n_threshold']}, subsets {rep['subsets']}")
    for part, d in sorted(rep["parts"].items()):
        t = d["test"]
        print(f"  {part:<22} test {t['supported']}/{t['unsupported']} (eligible {t['eligible']}, "
              f"{t['eligible_supported_share']:.0%} supported)  threshold {d['threshold']['supported']}/{d['threshold']['unsupported']}")
    return 0


def cmd_plan(a):
    cfg = _cfg(a)
    from .runner.plan import create_run

    systems = a.systems.split(",") if a.systems else None
    s = create_run(cfg, kind=a.kind, run_id=a.run_id, systems=systems, dry_run=a.dry_run, allow_dirty=a.allow_dirty,
                   cache_mode=a.cache, window_start=a.window_start)
    print(f"{'DRY RUN: nothing written' if a.dry_run else 'planned run ' + s['run_id']}")
    print(f"jobs {s['jobs']:,}  cache mode {s['cache_mode']}")
    for sy, t in s["per_system"].items():
        print(f"  {sy}: {t['jobs']:,} jobs {t['by_phase']}  expected cache hits {t['expected_cache_hits']:,}  "
              f"projected live spend ${t['projected_live_usd']:.4f} (reservation basis; at list price "
              f"${t['projected_live_usd_at_list_price']:.4f})")
    tot = s["projected_total_usd"]
    cap = cfg.raw["total_cap_usd"]
    print(f"projected total ${tot:.4f} against the ${cap:.0f} cap")
    by_vendor = {}
    for sy, t in s["per_system"].items():
        by_vendor[cfg.vendor_of(sy)] = by_vendor.get(cfg.vendor_of(sy), 0) + t["projected_live_usd"]
    gate_ok = tot <= cap and all(by_vendor[v] <= cfg.vendor(v)["cap_usd"] for v in by_vendor)
    for v, x in by_vendor.items():
        print(f"  {v}: ${x:.4f} of cap ${cfg.vendor(v)['cap_usd']:.2f}")
    if not gate_ok:
        print("SPEND GATE: projection exceeds a cap. Stop and ask the probe owner before Day 1 (manual 23.3).")
        return 5 if a.dry_run else 0
    print("SPEND GATE: passed")
    return 0


def cmd_run(a):
    cfg = _cfg(a)
    from .runner.engine import Runner

    r = Runner(cfg, a.run_id, phases=a.phase.split(",") if a.phase else None,
               systems=a.systems.split(",") if a.systems else None, cache_mode=a.cache,
               allow_code_change=a.allow_code_change, allow_dirty=a.allow_dirty,
               exit_when_blocked=a.exit_when_blocked, console=not a.quiet)
    return r.run()


def cmd_status(a):
    cfg = _cfg(a)
    from .ops import status

    while True:
        text, code = status(cfg, a.run_id, a.check)
        if a.watch:
            print("\033[2J\033[H" + text, flush=True)
            time.sleep(10)
            continue
        print(text, end="")
        return code


def cmd_pause_resume(a):
    cfg = _cfg(a)
    from .ops import control

    control(cfg, a.run_id, a.cmd, a.system, a.why or "")
    print(f"{a.cmd} requested for {a.system}; the runner applies it within a second")
    return 0


def cmd_show(a):
    from .ops import show

    print(show(_cfg(a), a.job_id, a.run_id, a.curl), end="")
    return 0


def cmd_trace(a):
    from .ops import trace

    print(trace(_cfg(a), a.job_id, a.run_id), end="")
    return 0


def cmd_replay(a):
    from .ops import replay_live, replay_offline

    cfg = _cfg(a)
    print((replay_live if a.live else replay_offline)(cfg, a.job_id, a.run_id), end="")
    return 0


def cmd_reparse(a):
    from .ops import reparse

    print(reparse(_cfg(a), a.run_id, a.parser_version), end="")
    return 0


def cmd_cache(a):
    from .ops import cache_invalidate, cache_stats, cache_verify

    cfg = _cfg(a)
    if a.action == "stats":
        print(cache_stats(cfg), end="")
    elif a.action == "verify":
        ok, msg = cache_verify(cfg)
        print(msg)
        return 0 if ok else 1
    else:
        if not a.reason:
            raise SystemExit("--reason is required to invalidate")
        print(cache_invalidate(cfg, a.system, a.after, a.reason), end="")
        if a.run_id:
            from .runner.obs import RunLogs

            RunLogs(cfg.runs_dir / a.run_id, a.run_id, console=False).deviation(
                f"cache invalidated (system={a.system}, after={a.after})", a.reason)
    return 0


def cmd_reconcile(a):
    from .ops import reconcile

    billed = {}
    for kv in a.vendor_billed or []:
        k, _, v = kv.partition("=")
        billed[k] = float(v)
    print(reconcile(_cfg(a), a.run_id, billed), end="")
    return 0


def cmd_verify(a):
    from .ops import verify

    ok, msgs = verify(_cfg(a), a.run_id)
    for m in msgs:
        print(("  " if ok else "  ") + m)
    print("VERIFY OK" if ok else "VERIFY FAILED")
    return 0 if ok else 1


def cmd_export(a):
    from .ops import export

    print(export(_cfg(a), a.run_id))
    return 0


def cmd_score(a):
    from .scorer.score import score_run

    cfg = _cfg(a)
    res = score_run(cfg, a.run_id, B=a.bootstrap)
    d = res["decision"]
    print(f"scored {res['n_test']} test examples; recommended {d['recommended']} (robust {d['robust']})")
    return 0


def cmd_report(a):
    from .report import build_report

    print(build_report(_cfg(a), a.run_id))
    return 0


def cmd_pipeline(a):
    """Post-run stages: export -> score -> report, each skipped when its inputs are unchanged."""
    cfg = _cfg(a)
    from .ops import export, provenance, run_dir
    from .pipeline import StageStore
    from .report import build_report
    from .runner.plan import SCORER_VERSION
    from .runner.state import StateDB
    from .scorer.score import score_run
    from .util import canonical_json, sha256_bytes

    d = run_dir(cfg, a.run_id)
    st = StateDB(d / "state.sqlite", readonly=True)
    digest = sha256_bytes(canonical_json([list(r) for r in st.q(
        "SELECT attempt_id, status, valid, p_supported, counted, raw_sha256 FROM attempts ORDER BY attempt_id")]
        + [list(r) for r in st.q("SELECT * FROM parses ORDER BY attempt_id, parser_version")]
        + [st.meta("export_parser_versions")]))
    st.close()
    store = StageStore(d / "state.sqlite", on_event=lambda e, f: print(f"{e}: {f}"))
    scorer_version = a.scorer_version or SCORER_VERSION
    _, ex = store.run("export", "export-v1", {"state": digest}, lambda: [export(cfg, a.run_id)])
    _, sc = store.run("score", scorer_version, {"results": ex, "thresholds": cfg.raw["thresholds"],
                                                "cost_model": cfg.raw["cost_model"], "B": a.bootstrap or cfg.raw["bootstrap_resamples"]},
                      lambda: (score_run(cfg, a.run_id, B=a.bootstrap, scorer_version=scorer_version),
                              [d / "scores" / "scores.json"])[1])
    store.run("report", "report-v1", {"scores": sc}, lambda: [build_report(cfg, a.run_id)])
    provenance(cfg, a.run_id)
    store.close()
    return 0


def cmd_backup(a):
    from .ops import backup, final_archive

    cfg = _cfg(a)
    if a.final:
        print(final_archive(cfg, a.run_id))
    else:
        print(backup(cfg, a.run_id), end="")
    return 0


def cmd_mock(a):
    from .mock_vendor import serve

    serve(a.host, a.port)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="probe", description="Grounding checks with decision models")
    p.add_argument("--config", default=os.environ.get("PROBE_CONFIG", "probe.yaml"))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="check the environment").set_defaults(fn=cmd_doctor)
    s = sub.add_parser("sample", help="draw the sample and write the manifest (no-op if inputs unchanged)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_sample)
    s = sub.add_parser("plan", help="create a run and materialise its job plan; --dry-run prints the spend gate")
    s.add_argument("--kind", default="results", choices=["results", "smoke"])
    s.add_argument("--run-id")
    s.add_argument("--systems")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--allow-dirty", action="store_true")
    s.add_argument("--cache", choices=["read-write", "read-only", "refresh", "off"])
    s.add_argument("--window-start", help="ISO time; for a run rebuilt inside an earlier run's 48-hour window")
    s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("run", help="run every job not yet succeeded (safe to repeat)")
    s.add_argument("--run-id", required=True)
    s.add_argument("--phase")
    s.add_argument("--systems")
    s.add_argument("--cache", choices=["read-write", "read-only", "refresh", "off"])
    s.add_argument("--allow-code-change", action="store_true")
    s.add_argument("--allow-dirty", action="store_true")
    s.add_argument("--exit-when-blocked", action="store_true", help="exit instead of waiting while a system is paused")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("status")
    s.add_argument("--run-id", required=True)
    s.add_argument("--watch", action="store_true")
    s.add_argument("--check", action="store_true", help="exit 1 and alert if the heartbeat is stale")
    s.set_defaults(fn=cmd_status)
    for name in ("pause", "resume"):
        s = sub.add_parser(name)
        s.add_argument("--run-id", required=True)
        s.add_argument("--system", required=True, help="e.g. E or C,D,E")
        s.add_argument("--why")
        s.set_defaults(fn=cmd_pause_resume)
    s = sub.add_parser("show")
    s.add_argument("job_id")
    s.add_argument("--run-id")
    s.add_argument("--curl", action="store_true")
    s.set_defaults(fn=cmd_show)
    s = sub.add_parser("trace")
    s.add_argument("job_id")
    s.add_argument("--run-id")
    s.set_defaults(fn=cmd_trace)
    s = sub.add_parser("replay")
    s.add_argument("job_id")
    s.add_argument("--run-id")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--offline", action="store_true")
    g.add_argument("--live", action="store_true")
    s.set_defaults(fn=cmd_replay)
    s = sub.add_parser("reparse")
    s.add_argument("--run-id", required=True)
    s.add_argument("--parser-version")
    s.set_defaults(fn=cmd_reparse)
    s = sub.add_parser("cache")
    s.add_argument("action", choices=["stats", "verify", "invalidate"])
    s.add_argument("--system")
    s.add_argument("--after")
    s.add_argument("--reason")
    s.add_argument("--run-id", help="run whose deviations.md records the invalidation")
    s.set_defaults(fn=cmd_cache)
    s = sub.add_parser("reconcile")
    s.add_argument("--run-id")
    s.add_argument("--vendor-billed", nargs="*", help="vendor=USD from each billing dashboard, e.g. openai=9.81")
    s.set_defaults(fn=cmd_reconcile)
    for name, fn in (("verify", cmd_verify), ("export", cmd_export), ("report", cmd_report)):
        s = sub.add_parser(name)
        s.add_argument("--run-id", required=True)
        s.set_defaults(fn=fn)
    s = sub.add_parser("score")
    s.add_argument("--run-id", required=True)
    s.add_argument("--bootstrap", type=int)
    s.set_defaults(fn=cmd_score)
    s = sub.add_parser("pipeline")
    s.add_argument("--run-id", required=True)
    s.add_argument("--bootstrap", type=int)
    s.add_argument("--scorer-version")
    s.set_defaults(fn=cmd_pipeline)
    s = sub.add_parser("backup")
    s.add_argument("--run-id", required=True)
    s.add_argument("--final", action="store_true", help="write the final archive tarball with SHA256SUMS")
    s.set_defaults(fn=cmd_backup)
    s = sub.add_parser("mock", help="serve the mock vendor")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8799)
    s.set_defaults(fn=cmd_mock)
    a = p.parse_args(argv)
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
