"""probe plan: create a run ID, write the run manifest and materialise the job plan (manual 15.1, 20.2)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

from .. import __version__
from ..adapters import build_request
from ..cache import ResponseCache, cache_key
from ..config import SYSTEMS, Config
from ..parsers import PARSER_VERSIONS
from ..sampler.sample import load_manifest, manifest_hash
from ..sampler.tokens import TokenCounter
from ..util import fsync_write, iso_ms, sha256_file, sha256_text
from .obs import RunLogs
from .state import StateDB

REPO_DIR = Path(__file__).resolve().parents[2]
SCORER_VERSION = "scorer-v1"


def git_info() -> dict:
    def g(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_DIR, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    commit = g("rev-parse", "HEAD")
    dirty = g("status", "--porcelain")
    return {"commit": commit or None, "dirty": bool(dirty), "dirty_files": dirty.splitlines()[:50] if dirty else []}


def job_id_of(claim_id: str, system: str, wording: str, run: int, phase: str) -> str:
    return sha256_text(f"{claim_id}|{system}|{wording}|{run}|{phase}")


def replicate_tag(phase: str, run: int) -> str | None:
    return {"main": "main", "wording": "main", "latency": "latency",
            "consistency": f"consistency-{run}"}.get(phase)


def planned_jobs(cfg: Config, manifest: list[dict], kind: str, systems: list[str]) -> list[dict]:
    """The full plan in run order: phase order, then the seeded example order."""
    m = sorted(manifest, key=lambda r: r["order_position"])
    test = [r for r in m if r["set"] == "test"]
    jobs = []
    if kind == "smoke":
        per = cfg.raw["smoke_examples_per_label"]
        sup = [r for r in test if r["label"] == 1][:per]
        uns = [r for r in test if r["label"] == 0][:per]
        phases = [("smoke", sorted(sup + uns, key=lambda r: r["order_position"]), "A", [1])]
    else:
        phases = []
        for ph in cfg.raw["phases"]:
            name = ph["name"]
            if name == "warmup":
                phases.append((name, test[: ph.get("examples", 20)], "A", [1]))
            elif name == "main":
                phases.append((name, m, "A", [1]))
            elif name == "latency":
                phases.append((name, [r for r in m if r["latency"]], "A", [1]))
            elif name == "consistency":
                phases.append((name, [r for r in m if r["consistency"]], "A", ph.get("runs", [2, 3])))
            elif name == "wording":
                phases.append((name, [r for r in m if r["wording"]], "B", [1]))
    bs = cfg.runner["block_size"]
    for pi, (phase, rows, wording, runs) in enumerate(phases):
        for run in runs:
            for rank, r in enumerate(rows):
                for s in systems:
                    jobs.append({"claim_id": r["claim_id"], "system": s, "wording": wording, "run": run,
                                 "phase": phase, "seq": pi * 10_000_000 + (run - 1) * 1_000_000 + rank,
                                 "block": rank // bs, "example": r})
    return jobs


def overhead_tokens(cfg: Config, tc: TokenCounter, system: str, wording: str) -> int:
    sc = cfg.system(system)
    n = tc.count(cfg.prompts["wordings"][wording]) + 12
    if sc["adapter"].startswith("openai_chat"):
        key = "system_D" if sc["adapter"] == "openai_chat_logprobs" else "system_E"
        n += tc.count(cfg.prompts["chat"][key]) + 10
        if sc["adapter"] == "openai_chat_confidence":
            n += 60  # JSON schema
    return n


def estimate_cost(cfg: Config, system: str, input_tokens: int) -> float:
    p = cfg.price(system)
    f = cfg.runner["reservation_input_factor"]
    return (input_tokens * f * p["input"] + cfg.system(system).get("max_output_tokens", 0) * p["output"]) / 1e6


def pkg_versions() -> dict:
    out = {}
    for name in ("httpx", "numpy", "scipy", "scikit-learn", "matplotlib", "tiktoken", "PyYAML", "uvicorn", "datasets"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def find_manifest(cfg: Config) -> Path:
    from ..sampler.sample import manifest_path

    p = manifest_path(cfg)
    if not p.exists():
        raise SystemExit(f"sample manifest {p} not found; run `probe sample` first")
    return p


def experiment_hash(cfg: Config) -> str:
    """Hash of everything in the config that changes a request or the plan. Caps, key aliases,
    timeouts, alerting and backup settings can change mid-run (with a deviation note); these cannot."""
    from ..util import canonical_json, sha256_bytes

    exp = {k: cfg.raw.get(k) for k in ("systems", "dataset", "seed", "phases", "smoke_examples_per_label")}
    exp["block_size"] = cfg.raw["runner"]["block_size"]
    return sha256_bytes(canonical_json(exp))


def create_run(cfg: Config, kind: str = "results", run_id: str | None = None, systems: list[str] | None = None,
               dry_run: bool = False, allow_dirty: bool = False, cache_mode: str | None = None,
               window_start: str | None = None) -> dict:
    systems = systems or [s for s in SYSTEMS if s in cfg.systems]
    mpath = find_manifest(cfg)
    manifest = load_manifest(mpath)
    tc = TokenCounter(cfg.cache_dir / "tokens.sqlite", cfg.raw["dataset"]["tokenizer"])
    jobs = planned_jobs(cfg, manifest, kind, systems)
    cache = ResponseCache(cfg.cache_dir / "responses.sqlite")
    mode = cache_mode or cfg.raw["cache"]["mode"]
    overhead = {(s, w): overhead_tokens(cfg, tc, s, w) for s in systems for w in ("A", "B")}
    totals: dict = {}
    for j in jobs:
        ex = j["example"]
        req = build_request(cfg, j["system"], ex["doc"], ex["claim"], j["wording"])
        j["request_sha256"] = req.request_sha256
        tag = replicate_tag(j["phase"], j["run"]) if kind == "results" else None
        j["replicate_tag"] = tag
        j["cache_key"] = cache_key(req.request_sha256, tag)
        j["est_input_tokens"] = ex["doc_tokens"] + ex["claim_tokens"] + overhead[(j["system"], j["wording"])]
        j["est_cost"] = estimate_cost(cfg, j["system"], j["est_input_tokens"])
        j["job_id"] = job_id_of(j["claim_id"], j["system"], j["wording"], j["run"], j["phase"])
        hit = (j["cache_key"] is not None and mode in ("read-write", "read-only")
               and cache.get(j["cache_key"]) is not None)
        t = totals.setdefault(j["system"], {"jobs": 0, "expected_cache_hits": 0, "projected_live_usd": 0.0,
                                             "projected_live_usd_at_list_price": 0.0, "by_phase": {}})
        t["jobs"] += 1
        t["by_phase"][j["phase"]] = t["by_phase"].get(j["phase"], 0) + 1
        if hit:
            t["expected_cache_hits"] += 1
        else:
            t["projected_live_usd"] += j["est_cost"]
            p = cfg.price(j["system"])
            t["projected_live_usd_at_list_price"] += (j["est_input_tokens"] * p["input"] +
                                                      cfg.system(j["system"]).get("max_output_tokens", 0) * p["output"]) / 1e6
    tc.close()
    cache.close()
    summary = {"kind": kind, "systems": systems, "jobs": len(jobs), "per_system": totals,
               "projected_total_usd": round(sum(t["projected_live_usd"] for t in totals.values()), 4),
               "cache_mode": mode}
    if dry_run:
        return summary

    gi = git_info()
    if gi["dirty"] and not allow_dirty:
        raise SystemExit("working tree has uncommitted changes; commit first (manual 14.2) or pass --allow-dirty for a test run")
    run_id = run_id or f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    run_dir = cfg.runs_dir / run_id
    if run_dir.exists():
        raise SystemExit(f"run {run_id} already exists")
    (run_dir / "raw").mkdir(parents=True)
    created = datetime.now(timezone.utc)
    # A run rebuilt after losing its state database declares the original window start, so answers
    # from inside the original 48-hour window are not flagged stale (manual 15.5, 16.5).
    wstart = datetime.fromisoformat(window_start.replace("Z", "+00:00")) if window_start else created
    lock = REPO_DIR / "uv.lock"
    rm = {
        "run_id": run_id,
        "kind": kind,
        "operator": os.environ.get("PROBE_OPERATOR") or os.environ.get("USER") or "unknown",
        "created_at": iso_ms(created),
        "run_window": {"start": iso_ms(wstart),
                       "end": iso_ms(wstart + timedelta(hours=cfg.runner["run_window_hours"]))},
        "harness_version": __version__,
        "repository": gi,
        "container_image_digest": os.environ.get("PROBE_IMAGE_DIGEST"),
        "lock_file_sha256": sha256_file(lock) if lock.exists() else None,
        "python": sys.version.split()[0],
        "os": platform.platform(),
        "packages": pkg_versions(),
        "config": {"path": str(cfg.path), "version": cfg.raw["config_version"], "sha256": cfg.hashes["config"],
                   "experiment_sha256": experiment_hash(cfg),
                   "file_sha256": cfg.hashes["config_file"]},
        "prompts": {"version": cfg.prompts.get("prompts_version"), "sha256": cfg.hashes["prompts"]},
        "price_table": {"version": cfg.prices.get("price_table_version"), "read_on": cfg.prices.get("read_on"),
                        "sha256": cfg.hashes["price_table"]},
        "error_map": {"version": cfg.error_map.get("error_map_version"), "sha256": cfg.hashes["error_map"]},
        "dataset": {"name": cfg.raw["dataset"]["name"], "revision": cfg.raw["dataset"].get("revision")},
        "sample_manifest": {"path": str(mpath.relative_to(cfg.home)), "sha256": manifest_hash(mpath)},
        "systems": {s: {"name": cfg.system(s)["name"], "model": cfg.system(s)["model"],
                        "model_returned": cfg.system(s).get("model_returned", cfg.system(s)["model"]),
                        "endpoint": cfg.system(s)["base_url"] + cfg.system(s)["path"],
                        "api_version_headers": cfg.system(s).get("headers") or {},
                        "key_alias": cfg.vendor(cfg.vendor_of(s))["key_alias"],
                        "parser_version": PARSER_VERSIONS[cfg.system(s)["parser"]]} for s in systems},
        "caps": {v: c["cap_usd"] for v, c in cfg.raw["vendors"].items()} | {"total": cfg.raw["total_cap_usd"]},
        "seed": cfg.raw["seed"],
        "bootstrap_seed": cfg.raw["bootstrap_seed"],
        "scorer_version": SCORER_VERSION,
        "cache_mode": mode,
        "endpoint_override": os.environ.get("PROBE_ENDPOINT_OVERRIDE"),
        "plan": {k: v for k, v in summary.items() if k != "per_system"} | {
            "per_system_jobs": {s: t["jobs"] for s, t in totals.items()}},
    }
    mbytes = json.dumps(rm, indent=2, sort_keys=True).encode()
    fsync_write(run_dir / "run_manifest.json", mbytes)  # read-only, never edited
    msha = sha256_file(run_dir / "run_manifest.json")

    db = StateDB(run_dir / "state.sqlite")
    with db.tx() as con:
        db.set_meta("run_id", run_id)
        db.set_meta("kind", kind)
        db.set_meta("manifest_sha256", msha)
        db.set_meta("created_at", rm["created_at"])
        db.set_meta("run_window", rm["run_window"])
        db.set_meta("systems", systems)
        db.set_meta("export_parser_versions", {s: rm["systems"][s]["parser_version"] for s in systems})
        for r in manifest:
            con.execute(
                "INSERT INTO examples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["claim_id"], r["set"], r["dataset"], r["part"], r["group"], r["label"], r["length_tercile"],
                 r["doc_tokens"], r["claim_tokens"], int(r["truncated"]), r["doc_sha256"], r["claim_sha256"],
                 r["order_position"], int(r["consistency"]), int(r["wording"]), int(r["latency"])),
            )
        now = iso_ms()
        con.executemany(
            "INSERT INTO jobs(job_id,claim_id,system,wording,run,phase,replicate_tag,request_sha256,cache_key,seq,block,"
            "state,est_input_tokens,est_cost,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,'planned',?,?,?)",
            [(j["job_id"], j["claim_id"], j["system"], j["wording"], j["run"], j["phase"], j["replicate_tag"],
              j["request_sha256"], j["cache_key"], j["seq"], j["block"], j["est_input_tokens"], j["est_cost"], now)
             for j in jobs],
        )
        for s in systems:
            con.execute("INSERT OR IGNORE INTO system_state(system) VALUES (?)", (s,))
    logs = RunLogs(run_dir, run_id, console=False)
    logs.append_call({"type": "run_manifest", "sha256": msha, "run_id": run_id})
    logs.event("run_planned", jobs=len(jobs), manifest_sha256=msha)
    if gi["dirty"]:
        logs.deviation("run planned from a working tree with uncommitted changes", "--allow-dirty was given")
    if window_start:
        logs.deviation(f"run window start declared as {rm['run_window']['start']}", "rebuilt run continuing an earlier window")
    if rm["endpoint_override"]:
        logs.deviation(f"endpoint override {rm['endpoint_override']}", "harness test against the mock vendor")
    db.close()
    summary["run_id"] = run_id
    summary["run_dir"] = str(run_dir)
    return summary
