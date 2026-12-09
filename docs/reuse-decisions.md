# Reuse decisions (manual 11)

This survey was done from documentation while building the harness, not as the full 3-hour spike on Day 0. The engineer should re-check the "reuse" rows against Section 11.2 during Day 0 and update this file.

| Component | Candidates looked at | Decision | Reason |
|---|---|---|---|
| Whole evaluation harness | [Inspect AI](https://inspect.aisi.org.uk/) (caching, eval logs, retry, checkpointing) | Build | Its cache keys on model input, not on our canonical request hash plus replicate tag. It has no provider for the three decision endpoints. Keeping exact raw bytes, a global spend ledger across runs and per-attempt write-once archives would need wrapping that costs more than the runner itself. |
| Dataset loading | Hugging Face `datasets` | Reuse | Pinned `revision=` gives the dataset commit; exported once to read-only JSONL. |
| Benchmark scoring | [MiniCheck repo](https://github.com/Liyan06/MiniCheck) | Adapt (check only) | Our 11-part balanced accuracy uses the same definition. Cross-check on Day 1 by feeding the same predictions to MiniCheck's scorer. |
| Vendor clients | OpenAI SDK, Google Gen AI SDK, LiteLLM | Build on httpx | The decision endpoints are new, and SDK and LiteLLM coverage is uncertain. A single httpx client with `retries=0` gives the same client for every system, raw bytes, and no hidden retries (manual 9.4). |
| Response cache | Hishel, joblib.Memory | Build (SQLite index) | Hishel follows HTTP cache semantics. We need a key of request hash plus replicate tag, validity re-checks on read, and invalidation by system and time. The index is about 80 lines over the existing archive. |
| Retries and rate limits | tenacity, aiolimiter | Build | Every attempt must be its own archived and charged row with its own span. Retry-After, cycles and breaker state live in the job table. A 40-line state machine is clearer than tenacity hooks. |
| Job state and resume | persist-queue | Build (plain SQLite) | The schema in manual 15 is the queue. Transactions are durable before the next step. |
| Idempotent stages | DVC, Snakemake, Prefect | Build (`pipeline.py`) | Ten stages with hash records. A workflow engine is not worth the extra dependency. |
| Logs, metrics, traces | structlog, prometheus_client, OpenTelemetry SDK | Build (JSONL in OTel span shape) | Files are the record (manual 19.2). The spans can be exported to a collector later. |
| Statistics | scikit-learn, scipy.stats, statsmodels, netcal | Reuse scipy (ranks, binomial test, normal); build ECE, DeLong, bootstrap | We need equal-count ECE (manual 27.2) and vectorised stratified paired bootstrap. Both are checked against hand calculations in `tests/test_unit.py`. |
| Charts | matplotlib | Reuse | Six static PNGs for the results note. |
| Mock vendor | respx, FastAPI, Toxiproxy | Build (plain ASGI on uvicorn) | Must run as a separate process so the crash test can kill the runner while requests are in flight. Slow responses, hangs and drops are injected in the app. |
