# Protocol deviations decided before the main run

Changes to the experiment config made after the Day 1 smoke test (`smoke-20261209`) and before any results run.
Each run's own `runs/<id>/deviations.md` records changes made during that run; this file records the ones
made before it, so they reach the report. Both changes alter requests, so they apply from the first results run.

| Date | Change | Why | Approved by |
|---|---|---|---|
| 2026-12-10 | **System D (GPT-6 Luna via chat, top-5 logprobs) dropped.** The probe compares four systems: A, B, C, E. H2 (C vs D calibration) is not tested. | Luna rejects `max_completion_tokens: 1` (it spends 4 completion tokens on a one-word answer), and with 4 or more tokens `top_logprobs` holds only the chosen token although 5 are requested, so p(supported) can only be 0 or 1. C still covers Luna through the Decisions API. | hbh, project thread, 10 Dec 2026 |
| 2026-12-10 | **System E (GPT-6.1 Sol chat) `max_completion_tokens` lowered from 512 to 128.** | The spend gate reserves the full output limit per call, so at 512 it projected $34.8 for E and failed the $25 OpenAI cap. In the smoke test E used at most 57 output tokens (mean 27, about 7 of them reasoning) and all 20 answers ended with `finish_reason: stop`. Answers that would need more than 128 tokens become invalid (truncated JSON) and are rerun once, then counted as invalid; none were seen. | hbh, project chat, 10 Dec 2026 |
