# Spec notes: conflicts, interpretations and Day 1 checks

The source of truth is the end-to-end manual (9 Dec 2026), which includes everything in the developer spec v4.0 (6 Dec 2026). Where they differ, the newer manual wins.

## Where the manual and v4.0 differ

| Topic | v4.0 | Manual (followed) |
|---|---|---|
| Price table | Read 4 Dec from third-party lists (OpenRouter, Nadir) | Read 9 Dec from vendor pages only; D adds cached $0.01, E adds cached $0.10 (`prices/prices-2026-12-09.yaml`) |
| Response cache, replicate tags, stale hits | Not present | Implemented (manual 16) |
| Traces, `probe trace`, `probe doctor`, `probe sample`, `probe pipeline`, `probe cache` | Not present | Implemented |
| Ledger entry kinds | 4 | 5 (adds `reused`) |
| results.csv columns | No source/stale/origin columns | Adds `source, stale, origin_run_id` |

## Interpretations (please confirm)

1. **Caps cover every run together.** The ledger lives at `<home>/ledger.sqlite`, not in one run's `state.sqlite` (manual 18.2 says "the caps cover all runs of the probe together").
2. **Drift guard.** The runner refuses to resume if prompts, the sample manifest, or the *experiment* config changed. The experiment config is systems, models, endpoints, params, dataset, seed and phases. Caps, key aliases, timeouts, alerting and the price table may change mid-run. Each such change is written to `deviations.md`. This is needed because the quota runbook (17.4) tells the operator to change the key alias, and the budget test raises a cap, without starting a new run.
3. **Run window of a rebuilt run.** A run rebuilt after losing its state database can be planned with `--window-start <original start>`, so answers from inside the original 48 hours are not flagged stale. Without it, every reused answer counts as stale.
4. **Stale hits in `deviations.md`** are written as one line per (system, origin date, origin run) with a count. The per-row list is in `stale_hits.jsonl`, so the file doesn't grow by thousands of lines.
5. **Phase order is per system.** Each system runs warm-up, main, latency, consistency, then wording. Within main, no system may lease a block more than 2 blocks of 50 ahead of the slowest unpaused system.
6. **results.csv** includes a `phase` column. The latency phase repeats (example, system, wording, run 1), so rows would not be unique without it.
7. **Decision Score** uses plain accuracy at 0.5 on the test set, as AA does. The headline accuracy stays the 11-part balanced average.
8. **LLM second check (cost view).** If E's answer is invalid for an escalated example, that example is treated as "not passed".
9. **Non-2xx responses** are recorded as not billed (`released`, $0). Timeouts and network errors are kept as `unconfirmed` at the reservation estimate. `probe reconcile` should confirm this against billing.

## What the code assumes about each API (verify on Day 1 with the smoke test)

| System | Request | Response fields used | Unverified |
|---|---|---|---|
| A Jev | `POST https://api.typesafe.ai/v1/systemone`, `Authorization: Bearer`, body `{model, state: {DOCUMENT, CLAIM}, questions: {supported: {type: noul, instructions}}}` | `model`, `answers.supported.noul`, `usage.input_tokens` | Whether `criteria` is required for `noul` (the docs are ambiguous). Rate-limit and out-of-credit formats (we guess 402 / 429 with "credit"). Request-ID header. Idempotency keys. |
| B Gemini | `POST https://generativelanguage.googleapis.com/v1beta/decisions`, `x-goog-api-key`, body `{model, input: [{type: text, text: "DOCUMENT:\n…"}, {type: text, text: "CLAIM:\n…"}], questions: {supported: {type: noul, instructions}}}` | `answers.supported.noul` (0.01 to 0.99), `usage.total_input_tokens` | **No model field is documented in the response**, so `model_check: if_present`. The text-block shape. Billing-disabled and quota formats. |
| C OpenAI Decisions | `POST https://api.openai.com/v1/decisions`, body `{model, input: [{role: user, content: [input_text DOCUMENT, input_text CLAIM]}], questions: [{type: predicate, name, instructions}]}` | `model`, `answers[0].probability`, refusal answers, `usage.input_tokens(_details)` | Whether `model` comes back as a dated snapshot. What the probability means (reported as undocumented). |
| D Luna chat | chat completions, `temperature 0, max_completion_tokens 1, logprobs, top_logprobs 5, reasoning_effort none` | `choices[0].logprobs.content[0].top_logprobs` | Whether logprobs and `temperature` are accepted with reasoning models. If logprobs are refused, D must switch to E's method: that is a config change, a new run and a reported deviation. |
| E Sol chat | chat completions, strict JSON schema `{answer: yes/no, confidence: int}`, `reasoning_effort low` (the lowest it lists; `none` is not offered), `max_completion_tokens 512` | message content JSON | Reasoning tokens are billed as output. Check E's real cost per check in the smoke test; the frozen estimate assumed 1 output token. |

## Open decisions still with the probe owner (manual 38.1)

Who accepts the dataset terms; the 2% slip and 95% block targets; the cost parameters; who gets alerts and can approve top-ups. Until then the code uses the proposed values in `probe.yaml` (`thresholds`, `cost_model`).
