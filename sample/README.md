# Frozen Day 0 sample (seed 20261204, LLM-AggreFact @ 981dfd0bd8e5)

Produced by `probe sample` against `lytang/LLM-AggreFact` revision
`981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4`: 3,000 test + 1,000 threshold rows,
plus 200-row consistency, latency and wording subsets.

The full manifest (`data/sample/manifest-20261204-981dfd0bd8e5.jsonl`) holds
benchmark document and claim text (CC BY-ND, evaluation only), so it is not
committed. This folder holds what is safe to commit:

- `manifest-...ids.jsonl`: one row per sampled example, text fields removed
  (ids, part, label, set, subsets, token counts, doc/claim SHA-256).
- `manifest-...report.json`: per-part counts, eligibility, exclusions.
- `SHA256SUMS`: hashes of the full manifest and report as written by the sampler,
  so a regenerated manifest can be checked byte-for-byte.

To regenerate: `uv sync --extra data && uv run probe sample` (needs `HF_TOKEN`).
