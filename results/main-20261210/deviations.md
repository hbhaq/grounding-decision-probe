# Deviations: run main-20261210

| Time (UTC) | Who | What | Why |
|---|---|---|---|
| 2026-12-10T00:25:25.422Z | runner | vendor openai: quota exhausted on key openai-probe-1; switched to fallback key openai-probe-2 (vendor spend so far $9.3839) | automatic key fallback |
- 2026-12-10T03:09:39Z Re-queued the 4 jobs that failed with HTTP 400 (B AggreFact-CNN-test-00299 main + consistency runs 2 and 3, Google content-policy block; E ExpertQA-dev-09339 main, hit the 128-token output cap) and sent them again with the unchanged config, at the probe owner's request.
