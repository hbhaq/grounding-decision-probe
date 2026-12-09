# Grounding checks with decision models: probe harness

Code for the probe specified in *Probe Specification: Grounding Checks with Decision Models (End-to-End Manual)* and the *Developer Specification (v4.0)*. It compares four systems on LLM-AggreFact, asking "is this claim supported by this document?":

| System | Model | How p(supported) is obtained |
|---|---|---|
| A | Jev 1.14 (`jev-1.14.0`, TypeSafe `POST /v1/systemone`) | native `noul` probability |
| B | Gemini Decision 1 (`gemini-decision-1`, `POST /v1beta/decisions`) | native `noul` probability |
| C | OpenAI Decisions (`gpt-6-luna`, `POST /v1/decisions`) | native predicate probability |
| ~~D~~ | ~~GPT-6 Luna via chat~~ | dropped 10 Dec 2026 after the smoke test, see [docs/deviations.md](docs/deviations.md) |
| E | GPT-6.1 Sol via chat | JSON answer + confidence 0 to 100 |

The run can be resumed after any crash or quota stop. It never pays for the same request twice: there is a response cache keyed on request hashes, and the pipeline stages are idempotent. While it runs you get events, traces, metrics, progress lines and alerts. Afterwards it can be audited through the run manifest, hash-chained call log, write-once raw archive, provenance and deviations log. Every harness test runs against a local mock vendor and makes no paid calls.

## Layout (manual 14.3)

```
probe/
  sampler/      fetch -> eligibility -> tokenize -> sample (seed 20261204), idempotent stages
  adapters/     one per system: build request, send, return raw exchange (no parsing, no retries)
  parsers/      raw response -> p_supported, tokens, model ID; versioned, offline only
  cache/        response cache: index over the raw archive (request hash + replicate tag)
  runner/       plan, scheduler, job state machine, retries, breaker, spend ledger, logs, traces, alerts
  scorer/       every metric, bootstrap CIs, H1 to H4, cost model, decision rule (stored data only)
  report/       summary table, six charts, worked examples
  mock_vendor/  imitates all four APIs and injects faults
  pipeline.py   stage records (input hashes, code version, output hashes)
  ops.py        status, show, trace, replay, reparse, export, verify, reconcile, cache, backup, provenance
probe.yaml      config (models, endpoints, caps, retry policy, phases, cost model)
prompts.yaml    every prompt string (versioned; any change = new experiment)
prices/         frozen price table read 9 Dec 2026 from vendor pages
errors.yaml     vendor error -> error class map
deploy/         systemd units (runner, heartbeat check, backup) and env template
tests/          unit tests + Section 22 harness tests against the mock
```

## Install

```bash
uv sync --frozen --extra data --extra dev     # Python 3.13, deps pinned in uv.lock
uv run pytest -m "not slow"                    # unit + harness tests, no paid calls (~10 min)
uv run pytest -m slow                          # full 19,280-job dry run against the mock (~12 min)
```

## Running the probe (order of the manual's checklist, Section 37)

1. **Keys and environment.** Copy `deploy/env.example` to `/etc/grounding-probe/env`. Set the three keys, `HF_TOKEN`, `PROBE_ALERT_WEBHOOK` and `PROBE_OPERATOR`. Set `dataset.revision` in `probe.yaml` to the Hugging Face commit, and `backup.sync_command` to your bucket. Then run `probe doctor`.
2. **Sample (Day 0, no spend).** `probe sample` downloads both splits at the pinned revision, applies eligibility, counts tokens (cached per document hash), and writes the frozen, read-only manifest under `data/sample/`. Running it again is a no-op.
3. **Spend gate (Day 0).** `probe plan --dry-run` prints the jobs per phase and system, the expected cache hits, and the projected spend against each cap. It exits 5 if the projection is over a cap.
4. **Harness tests (Day 1).** `uv run pytest`.
5. **Smoke test (Day 1, about 100 paid calls).** `probe plan --kind smoke` creates a smoke run, then `probe run --run-id <smoke run>`. Check by hand with `probe show`, `probe replay --offline` and `probe trace`, and look at the returned model IDs. If a vendor returns a dated snapshot, set `systems.X.model_returned` before the main run. Smoke answers go to the cache's `debug` namespace and never feed a results run.
6. **Main run (Day 2).** `probe plan` creates a run ID. Then `systemctl enable --now probe-runner@<run> probe-check@<run>.timer probe-backup@<run>.timer`. Watch with `probe status --run-id <run> --watch`.
7. **During the run.** Use `probe pause` / `probe resume --system C,D,E --why ...`. If a key runs out, follow the quota runbook in manual 17.4: top up, update `key_alias` in `probe.yaml` (allowed mid-run and logged), then `probe resume`. For any stall, restart the runner; nothing is lost and nothing is paid twice.
8. **End.** Run `probe verify`, then `probe reconcile --vendor-billed typesafe=.. google=.. openai=..`. Then run `probe pipeline` (export, score, report and provenance; each stage is skipped if its inputs are unchanged). Finish with `probe backup --final`.

All commands take `--config probe.yaml` (default) and follow manual 14.5. `probe run` is always safe to run again.

## How the spec's run properties are implemented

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

## Data and licensing

LLM-AggreFact is CC BY-ND 4.0 and for evaluation only. `data/`, `runs/`, `cache/` and the archive hold benchmark text, so they are git-ignored and must stay in internal storage. Worked examples in public write-ups use short excerpts only.

## Reused code and licences

httpx (BSD-3), PyYAML (MIT), numpy (BSD-3), scipy (BSD-3), scikit-learn (BSD-3), matplotlib (PSF-based), tiktoken (MIT), uvicorn (BSD-3), Hugging Face `datasets` (Apache-2.0). Why each component was reused, adapted or built is recorded in [docs/reuse-decisions.md](docs/reuse-decisions.md).

## Before the first paid call

[docs/spec-notes.md](docs/spec-notes.md) lists what the code assumes about each vendor API (from public docs as of 9 Dec 2026), where the two specs differ, and what the Day 1 smoke test must confirm.
