# Grounding checks with decision models

**Can a cheap decision model replace a frontier LLM for checking whether an AI-written claim is backed by its source, and how much of that checking can run without a person?**

This repository holds the harness, prompts, scorer and results of a probe that sent the same 4,000 grounding checks from [LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) to three decision models and to a frontier chat model, and measured accuracy, calibration, automation, cost and latency. The probe ran on 10 December 2026 and cost about $11 in API calls.

The full write-up is in [docs/report/grounding-checks-report.pdf](docs/report/grounding-checks-report.pdf). This README is the short version.

## TL;DR

- **Accuracy is a three-way tie.** Jev 1.14 (78.6%), GPT-6.1 Sol (78.5%) and Gemini Decision 1 (78.0%) are statistically level. OpenAI Decisions trails at 75.6%.
- **Only the decision models' confidence can be trusted.** Jev and Gemini have calibration errors (ECE) of 0.05 and 0.04. Sol's is 0.19, and 77% of its mistakes come with 95% confidence or more.
- **Decision models are 20 to 40 times cheaper and about 10 times faster.** $5 to $11 per 100,000 checks against $212 for Sol; p95 latency 156 to 386 ms against 2.7 s.
- **Nothing can approve claims unattended at a 2% error target on this benchmark.** Jev and Gemini can auto-reject about 1 claim in 10 at about 93% precision; Sol and OpenAI Decisions cannot settle any.
- **The traffic matters more than the model** (exploratory). At a realistic 20% share of bad claims, Jev and Gemini could auto-approve about 19% of claims at 2% error; at 10%, more than half.

**Recommendation:** use Jev or Gemini as the grounding check. Running both and reviewing their disagreements sends 10% of claims to a person but catches only about a quarter of either model's mistakes, because the two mostly fail on the same claims (15% of claims are wrong for both). Measure your deployment's real share of unsupported claims before setting automation targets.

## Systems compared

| | System | Type | How p(supported) is obtained | List price per 1M tokens (9 Dec 2026) |
|---|---|---|---|---|
| A | Jev 1.14 (TypeSafe AI, `jev-1.14.0`) | Decision model | Native yes/no probability | $0.042 in, $0 out |
| B | Gemini Decision 1 (Google, `gemini-decision-1`) | Decision model | Native yes/no probability | $0.10 in, $0 out |
| C | OpenAI Decisions (`gpt-6-luna`) | Decision model | Native predicate probability | $0.10 in, $0 out |
| E | GPT-6.1 Sol (OpenAI chat) | Frontier baseline | JSON answer plus stated confidence 0 to 100 | $2.00 in, $10.00 out |

A fifth arm, D (GPT-6 Luna through chat with log-probabilities), was dropped after the smoke test because Luna only returns the chosen token's log-probability, so its p(supported) could only be 0 or 1.

Every system received the same document, claim and question: *"Is every statement in the CLAIM supported by the DOCUMENT? Answer yes only if all of it is supported; if any part is missing from or contradicted by the DOCUMENT, answer no."* All prompt strings are in [prompts.yaml](prompts.yaml).

## Data

[LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) (Tang, Laban and Durrett, 2024) at revision `981dfd0`: 11 human-labelled datasets of AI-written sentences marked supported or not supported by their source, covering retrieval-grounded answers (RAGTruth, ClaimVerify, FactCheck-GPT, REVEAL, LFQA, ExpertQA, WiCE) and summaries (AggreFact-CNN, AggreFact-XSum, TofuEval-MediaSum, TofuEval-MeetingBank).

- **Test set:** 3,000 claims, 272 or 273 per part, balanced within each part (48% unsupported overall). Headline metric is the benchmark's own: balanced accuracy averaged over the 11 parts.
- **Threshold set:** 1,000 claims from the development split, used only to choose automation lines.
- **Subsets:** 200 claims each for clean latency, repeat consistency (3 runs) and rewording sensitivity.
- Sample seed `20261204`. The sampled IDs, labels and token counts (no text) are in [sample/](sample/).

## Results

Test set, 3,000 claims per system. Full table in [results/main-20261210/scores/scores.json](results/main-20261210/scores/scores.json) and Appendix A of the report.

| Measure | A Jev 1.14 | B Gemini Decision 1 | C OpenAI Decisions | E GPT-6.1 Sol |
|---|---|---|---|---|
| Balanced accuracy, 11-part avg (95% CI) | **78.6%** (77.2–80.0) | 78.0% (76.6–79.5) | 75.6% (74.2–77.1) | 78.5% (77.1–80.0) |
| ECE (lower is better) | 0.052 | **0.041** | 0.145 | 0.186 |
| Brier score (lower is better) | **0.143** | 0.153 | 0.186 | 0.190 |
| AUROC | 0.876 | 0.861 | 0.844 | **0.878** |
| Confident mistakes (≥95% and wrong) | 84 (2.8%) | **58 (1.9%)** | 314 (10.5%) | 466 (15.5%) |
| Share settled automatically at 2% slip | 9.4% | **9.8%** | 0% | 0% |
| p50 / p95 latency (ms) | **91 / 156** | 176 / 301 | 188 / 386 | 1,663 / 2,687 |
| API cost per 100k checks | **$4.99** | $9.78 | $11.31 | $211.61 |
| Total per 100k incl. $0.25 human review | $23,855 | **$23,797** | $25,011 | $25,212 |
| Flip rate (same claim, 3 runs) | 2.0% | 0.0% | 0.0% | 1.5% |
| Actual spend, main run | $0.24 | $0.47 | $0.51 | $9.83 |

![Accuracy with 95% bootstrap intervals](docs/figures/f1_accuracy.png)

**Calibration is what separates them.** Jev and Gemini follow the diagonal; OpenAI Decisions and Sol pile their answers at 0 and 1, and when Sol says 99% the claim is supported only about 83% of the time. Sol used just 34 distinct probability values across 3,000 claims.

![Reliability diagrams and probability histograms](docs/figures/f3_reliability.png)

**No system reaches 2% slip on auto-approvals** with at least 20 passed claims (lowest: Gemini 2.1%, Jev 2.8%, Sol 7.7%, OpenAI Decisions 13.0%).

![Share passed against slip](docs/figures/f4_slip.png)

![Cost against latency](docs/figures/f5_cost_latency.png)

### Pre-registered hypotheses

| Hypothesis | Result |
|---|---|
| H1: each decision model is within 2 points of Sol on accuracy (TOST, Holm-corrected) | Supported for Jev (+0.1, p = 0.004) and Gemini (−0.5, p = 0.018). Not for OpenAI Decisions (−2.9, 90% CI −4.1 to −1.6). |
| H2: the Decisions API is better calibrated than the same model through chat | Not tested (System D dropped). |
| H3: some decision model has ECE ≤ 0.05 and automates ≥ 70% at 2% slip | Not supported. Best is Gemini, ECE 0.041 but 9.8% automated. |
| H4: ranking by total cost differs from ranking by API price | Supported. Jev and Gemini swap places once review cost is counted. |

The pre-registered decision rule requires a usable pass line, so it **recommends no system for unattended approval** on this benchmark.

### Exploratory what-ifs (not pre-registered)

These re-score the saved answers offline at no cost. Treat them as guidance, not headline results.

- **Looser error targets.** At 5% allowed slip Jev settles 13% and Gemini 15% of claims; at 10%, 30% and 26%. Sol and OpenAI Decisions settle nothing until 15%.
- **Realistic bad-claim rates.** Re-weighting the test answers to 20% unsupported lets Jev and Gemini auto-approve about 19% at about 2% error; at 10%, every system clears 50%. Pass lines are chosen on the threshold set re-weighted to each mix; the mixes are simulated, so confirm on real traffic.
- **Combining models.** Averaging Jev and Gemini gives 78.8% accuracy and ECE 0.029 for about $15 per 100k. When they disagree (10% of claims) Jev is right only 54% of the time, so disagreement is a useful review signal, but a limited one: the two mostly make the same mistakes.
- **Error overlap.** Of Jev's 594 wrong answers, Gemini also gets 458 wrong (77%; 74% of Gemini's 619), and their probabilities correlate at 0.92. 15% of claims are wrong for both with no disagreement to flag them, so reviewing disagreements catches 136 of Jev's errors (about a quarter). Other pairings are no more independent: Jev with Sol shares 77% of errors, Gemini with Sol 69 to 70%, and the least overlapping pair (OpenAI Decisions with Sol) 56 to 63%. A second model is a cheap review filter, not an independent check.
- **Recalibration** (isotonic, fitted on the threshold set) brings Sol's ECE to 0.055 but still does not let it automate anything: its coarse confidences cannot be separated by a threshold.
- **Cost model.** Across 27 scenarios (review cost, cost of a missed error, bad-claim share) Gemini has the lowest total in all 27, just ahead of Jev; Sol costs $500 to $3,500 more per 100k every time.

![Auto-approval share at realistic bad-claim rates](docs/figures/f7_prevalence.png)

## Install

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). All dependencies are pinned in `uv.lock`.

```bash
git clone https://github.com/hbhaq/grounding-decision-probe
cd grounding-decision-probe
uv sync --frozen --extra data --extra dev
uv run pytest -m "not slow"     # unit + harness tests against a local mock vendor, no paid calls (~10 min)
uv run pytest -m slow           # full dry run of every job against the mock (~12 min)
```

## Reproduce the analysis from the committed results (no API keys)

`results/main-20261210/results.csv` holds every answer from the run (claim ID, part, gold label, system, p(supported), latency, tokens, cost) and no benchmark text. The exploratory analyses re-run from it directly:

```bash
uv run python results/main-20261210/analysis/slip.py      # automation at 2/5/10/15% slip
uv run python results/main-20261210/analysis/whatif.py    # rewrites analysis/whatif.json (byte-identical to the committed one)
uv run python results/main-20261210/analysis/error_overlap.py  # which mistakes the systems share; writes analysis/error_overlap.json
```

## Run the probe yourself

A full re-run costs about $11 at December 2026 prices and is capped at $30 by the spend ledger.

**1. Credentials.** The harness reads keys from the environment and never prints them. Copy [deploy/env.example](deploy/env.example) to `.env` (git-ignored) or to `/etc/grounding-probe/env` for the systemd setup, and fill in:

| Variable | For |
|---|---|
| `JEV_API_KEY` | System A (TypeSafe AI) |
| `GEMINI_API_KEY` | System B (Google) |
| `OPENAI_API_KEY` | Systems C and E |
| `OPENAI_API_KEY_2` | Optional fallback used automatically if the first OpenAI key runs out of quota |
| `HF_TOKEN` | Downloading LLM-AggreFact (a gated dataset; accept its terms on Hugging Face first) |
| `PROBE_ALERT_WEBHOOK`, `PROBE_OPERATOR` | Optional: alert webhook and operator name for the run manifest |

```bash
set -a; source .env; set +a
uv run probe doctor             # checks keys are present, config, dataset revision
```

**2. Sample (no spend).** Downloads LLM-AggreFact at the pinned revision, applies eligibility, counts tokens and writes the frozen manifest to `data/sample/`. Running it again is a no-op. Check the result against [sample/SHA256SUMS](sample/SHA256SUMS).

```bash
uv run probe sample
uv run probe plan --dry-run     # projected spend per system against the caps; exits 5 if over
```

**3. Smoke test (about 100 paid calls, a few cents).** Confirms the APIs, model IDs and parsers before spending real money.

```bash
uv run probe plan --kind smoke                  # prints the smoke run ID
uv run probe run --run-id <smoke-run>
uv run probe status --run-id <smoke-run>
uv run probe show <job-id> --run-id <smoke-run>   # inspect one answer; also `probe replay`, `probe trace`
```

**4. Main run.** Resumable after any crash or quota stop, and never pays for the same request twice (response cache keyed on request hashes).

```bash
uv run probe plan                               # prints the run ID
uv run probe run --run-id <run>                 # safe to re-run at any time
uv run probe status --run-id <run> --watch
```

For unattended runs on a VM, use the systemd units in [deploy/](deploy/): `systemctl enable --now probe-runner@<run> probe-check@<run>.timer probe-backup@<run>.timer`. Pause and resume with `probe pause --run-id <run> --system E` and `probe resume --run-id <run> --system E --why ...`.

**5. Score offline.** Everything after the run uses stored data only.

```bash
uv run probe verify --run-id <run>              # hash chain and archive checks
uv run probe pipeline --run-id <run>            # export -> score -> report -> provenance, each skipped if unchanged
```

Outputs land in `runs/<run>/`: `results.csv`, `scores/`, `report/` (summary table and charts), `deviations.md` and `provenance.json`. All commands accept `--config probe.yaml`.

## Repository layout

```
probe/
  sampler/       fetch -> eligibility -> tokenize -> sample (seed 20261204)
  adapters/      one per system: build request, send, return raw exchange
  parsers/       raw response -> p_supported, tokens, model ID (versioned, offline)
  cache/         response cache over the raw archive
  runner/        plan, scheduler, retries, circuit breaker, spend ledger, logs, alerts
  scorer/        metrics, bootstrap CIs, hypotheses H1 to H4, cost model, decision rule
  report/        summary table and charts
  mock_vendor/   imitates all vendor APIs and injects faults (used by the tests)
  ops.py         status, show, trace, replay, reparse, export, verify, reconcile, backup, provenance
probe.yaml       config: models, endpoints, caps, retry policy, phases, thresholds, cost model
prompts.yaml     every prompt string (versioned)
prices/          frozen price table read 9 Dec 2026 from vendor pages
sample/          sampled IDs, labels and hashes (no benchmark text)
results/main-20261210/
  results.csv    every answer of the run (19,200 rows, no benchmark text)
  scores/        per-system scores and scores.json (all metrics, CIs, hypotheses)
  analysis/      exploratory what-if scripts and their output
  deviations.md, provenance.json
docs/
  report/        the full probe report (PDF)
  figures/       charts used in this README and the report
  deviations.md  protocol changes made before the main run
  spec-notes.md  vendor API assumptions and smoke-test findings
  harness.md     how checkpointing, retries, the spend ledger and auditing are implemented
  reuse-decisions.md
deploy/          systemd units and the env template
tests/           unit and harness tests (mock vendor only, no paid calls)
```

Results were produced at commit `9a2c158`. The provenance chain in [provenance.json](results/main-20261210/provenance.json) links every result row to its archived raw response, request hash, sample-manifest row and dataset revision. The raw response archive itself is not published because it contains benchmark text.

## Limitations

- **One benchmark, one task.** LLM-AggreFact is English and mostly news, Wikipedia and web text. Expert-domain answers (ExpertQA) were the weakest part for every system, at 57 to 59%.
- **The automation targets are proposals.** The 2% slip and 95% block targets and the cost parameters ($0.25 per review, $5 per missed error, 20% bad claims) were fixed before the run; the "no system recommended" outcome depends on them.
- **The balanced mix understates automation.** Real traffic usually has far fewer bad claims than 48%; the re-weighted what-ifs choose pass lines in-sample and need confirming on real data.
- **Some errors are label ambiguity.** Several claims that all four systems confidently called supported look supported on reading; this caps achievable accuracy near 79%.
- **One elicitation method for Sol.** Sampling several answers or other methods might calibrate a chat model better, at higher cost.
- **Integration effort was not scored** ([integration_log.yaml](integration_log.yaml) is empty).
- **Point-in-time.** Models and prices are as of 9 and 10 December 2026; vendors update models without notice. The whole probe re-runs for about $11.

## Data licence and what is not in this repository

LLM-AggreFact is licensed **CC BY-ND 4.0** and is used here for evaluation only. No benchmark documents or claims are committed: `data/`, `runs/`, `cache/` and the raw archive are git-ignored, and `sample/` and `results/` contain only IDs, labels, hashes and model outputs. The report quotes a few short, credited excerpts. To get the text, run `probe sample` with your own Hugging Face token.

No API keys or tokens are stored in the repository; the harness only reads them from the environment.

## Licence

Code is released under the [MIT licence](LICENSE). Results, figures and the report (`results/`, `docs/report/`, `docs/figures/`) are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LLM-AggreFact keeps its own CC BY-ND 4.0 licence.

## Credit and citation

Probe designed and run by Genie, Emumba's GenAI R&D group.

Benchmark: Liyan Tang, Philippe Laban and Greg Durrett, *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*, EMNLP 2024, and the authors of its 11 source datasets.

```bibtex
@misc{grounding-decision-probe-2026,
  title  = {Grounding Checks with Decision Models: Jev, Gemini Decision and OpenAI Decisions vs GPT-6.1 Sol},
  author = {{Genie, Emumba}},
  year   = {2026},
  note   = {Probe run main-20261210},
  url    = {https://github.com/hbhaq/grounding-decision-probe}
}

@inproceedings{tang-etal-2024-minicheck,
  title     = {MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents},
  author    = {Tang, Liyan and Laban, Philippe and Durrett, Greg},
  booktitle = {Proceedings of EMNLP 2024},
  year      = {2024}
}
```

Third-party code: httpx (BSD-3), PyYAML (MIT), numpy (BSD-3), scipy (BSD-3), scikit-learn (BSD-3), matplotlib (PSF-based), tiktoken (MIT), uvicorn (BSD-3), Hugging Face `datasets` (Apache-2.0). Why each was reused is in [docs/reuse-decisions.md](docs/reuse-decisions.md).
