"""Read results from the state database only (manual 25.7). Used by export and the scorer."""

from __future__ import annotations

import json

from ..config import Config
from ..runner.state import StateDB

RESULT_PHASES = ("main", "latency", "consistency", "wording")


def model_ok(cfg: Config, s: str, returned: str | None) -> bool:
    sc = cfg.system(s)
    exp = sc.get("model_returned") or sc["model"]
    if returned is None:
        return sc.get("model_check", "required") != "required"
    return returned == exp


def result_rows(state: StateDB, cfg: Config, include_warmup: bool = False) -> list[dict]:
    """One row per job in a final state (succeeded or protocol_failure), plus unfinished jobs
    flagged as missing, using the export parser version recorded in the state database."""
    pv = state.meta("export_parser_versions", {})
    phases = RESULT_PHASES + (("warmup", "smoke") if include_warmup else ("smoke",))
    q = f"""
    SELECT j.job_id, j.claim_id, j.system, j.wording, j.run, j.phase, j.state AS job_state, j.attempts,
           e.set_name, e.dataset, e.part, e.grp, e.label, e.length_tercile, e.doc_tokens, e.claim_tokens, e.truncated,
           e.order_position,
           a.attempt_id, a.source, a.stale, a.origin_run_id, a.origin_t_received, a.http_status, a.error_class,
           a.valid AS valid_at_run, a.validity_reason, a.p_supported AS p_at_run, a.parser_version AS parser_at_run,
           a.model_id_returned, a.latency_ms, a.latency_total_ms, a.retries, a.input_tokens, a.output_tokens,
           a.cached_tokens, a.cost_usd, a.cost_status, a.paused_before, a.t_sent, a.t_received, a.flags
    FROM jobs j JOIN examples e ON e.claim_id = j.claim_id
    LEFT JOIN attempts a ON a.attempt_id = COALESCE(j.counted_attempt_id,
        (SELECT attempt_id FROM attempts x WHERE x.job_id=j.job_id AND x.status='done' ORDER BY x.attempt_no DESC LIMIT 1))
    WHERE j.phase IN ({','.join('?' * len(phases))})
    ORDER BY j.system, j.phase, j.claim_id, j.wording, j.run
    """
    rows = []
    for r in state.q(q, phases):
        d = dict(r)
        s = d["system"]
        ver = pv.get(s)
        p, valid, reason, parser_version = d["p_at_run"], d["valid_at_run"], d["validity_reason"], d["parser_at_run"]
        if d["attempt_id"] and ver and ver != d["parser_at_run"]:
            pr = state.one("SELECT * FROM parses WHERE attempt_id=? AND parser_version=?", (d["attempt_id"], ver))
            if pr is not None:
                parser_version = ver
                p = pr["p_supported"]
                ok = (pr["error_class"] is None and p is not None and 0 <= p <= 1
                      and d["http_status"] is not None and 200 <= d["http_status"] < 300
                      and model_ok(cfg, s, pr["model_id_returned"]))
                valid = int(ok)
                reason = None if ok else (pr["reason"] or "invalid under export parser")
        if d["job_state"] not in ("succeeded", "protocol_failure"):
            valid, reason = 0, f"not completed ({d['job_state']})"
            d["missing"] = 1
        else:
            d["missing"] = 0
        d["p_supported"] = p if valid else None
        d["valid"] = int(bool(valid))
        d["validity_reason"] = reason
        d["parser_version"] = parser_version
        d["model_id"] = cfg.system(s)["model"]
        flags = json.loads(d["flags"]) if d.get("flags") else []
        d["flags"] = flags
        rows.append(d)
    return rows
