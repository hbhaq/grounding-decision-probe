# Harness internals

How the run properties required by the probe specification are implemented. See the [README](../README.md) for the results and how to run the probe.

| Requirement | Where |
|---|---|
| Per-call checkpointing: lease → send → archive (fsync, rename, read-only) → commit; WAL + synchronous=FULL | `runner/engine.py` `one_attempt`, `finish` |
| Crash recovery: archived-but-uncommitted responses are committed; in-flight ones become `orphaned` and are counted as unconfirmed spend | `Runner.recover` |
| File lock on the run directory; drift guard (requests, prompts, experiment config, manifest) | `acquire_lock`, `check_drift` |
| Retries 1/4/16 s ±20%, Retry-After ≤120 s, 3 cycles of 10 min; circuit breaker; quota/auth/model-change/budget pauses | `finish`, `lease`, `pause` |
| Global spend ledger (all runs count against the caps), gate before every live call, projection every 200 jobs, alerts at 50/80/95/100% | `runner/ledger.py`, `after_settle`, `project` |
| Response cache: index over the archive; replicate tags; refuses on hash/model/endpoint/parser mismatch; stale hits reused and flagged | `cache/`, `try_cache` |
| Logs, OpenTelemetry-shaped spans, 60 s metrics, 30 s progress lines, webhook alerts with a 15-min dedupe, stall detection with stack dump, SIGUSR1 dump | `runner/obs.py`, `monitor`, `dump_state` |
| Run manifest (read-only), hash-chained `calls.jsonl` anchored at the manifest hash, deviations.md, provenance.json, `probe verify` | `runner/plan.py`, `ops.py` |
| Offline re-parse with parser versions kept side by side; byte-identical `results.csv` | `ops.reparse`, `ops.export` |

