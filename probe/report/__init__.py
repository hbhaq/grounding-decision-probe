"""probe report: the summary table, six named charts and worked examples, from the scorer's
output and stored data only (manual 29, 34).

Static PNGs for the results note. Colours: the validated categorical order (slots 1 to 5)
from the dataviz reference palette, one fixed colour per system, never re-ordered.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import Config  # noqa: E402
from ..runner.state import StateDB  # noqa: E402
from ..sampler.sample import load_manifest  # noqa: E402
from ..scorer.data import result_rows  # noqa: E402

COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold")
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _label(s, res):
    return f"{s} {res['systems'][s]['name']}"


def charts(res: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    systems = [s for s in res["systems"] if res["systems"][s].get("accuracy_11part") is not None]
    paths = []

    # 1. reliability diagram per system (10 fixed-width bins)
    fig, axes = plt.subplots(1, len(systems), figsize=(3 * len(systems), 3.2), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], systems):
        bins = [b for b in res["systems"][s]["reliability"] if b["n"]]
        ax.plot([0.5, 1], [0.5, 1], color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
        ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], color=COLORS[s], linewidth=2,
                marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        _style(ax, _label(s, res), "mean confidence", "accuracy" if s == systems[0] else "")
        ax.set_xlim(0.45, 1.02)
        ax.set_ylim(0.3, 1.02)
        ax.text(0.47, 0.33, f"ECE {res['systems'][s]['ece']:.3f}", color=TEXT, fontsize=8)
    fig.suptitle("1. Reliability diagram (10 bins; dashed = perfectly calibrated)", x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    paths.append(_save(fig, out / "1_reliability.png"))

    # 2. share automated vs slip curves
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s in systems:
        c = [p for p in res["systems"][s]["automation_curve"] if p["slip"] is not None]
        ax.plot([p["slip"] * 100 for p in c], [p["share_automated"] * 100 for p in c], color=COLORS[s], linewidth=2,
                label=_label(s, res))
    ax.axvline(2, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(2.1, 2, "2% slip target", color=TEXT2, fontsize=8)
    _style(ax, "2. Share automated against slip (test set)", "slip: unsupported among passed (%)", "share automated (%)")
    ax.set_xlim(0, 20)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(_save(fig, out / "2_automation_vs_slip.png"))

    # 3. accuracy against API cost per 100k, log scale, with Pareto frontier
    fig, ax = plt.subplots(figsize=(6.5, 4))
    pts = [(s, res["systems"][s]["cost_per_check"] * 1e5, res["systems"][s]["accuracy_11part"] * 100)
           for s in systems if res["systems"][s].get("cost_per_check")]
    for s, x, y in pts:
        lo, hi = res["systems"][s].get("accuracy_11part_ci") or [None, None]
        if lo is not None:
            ax.plot([x, x], [lo * 100, hi * 100], color=COLORS[s], linewidth=2)
        ax.scatter([x], [y], s=64, color=COLORS[s], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(_label(s, res), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8, color=TEXT)
    front = []
    for s, x, y in sorted(pts, key=lambda t: t[1]):
        if not front or y > front[-1][2]:
            front.append((s, x, y))
    if len(front) > 1:
        ax.plot([f[1] for f in front], [f[2] for f in front], color=TEXT2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.set_xscale("log")
    _style(ax, "3. Accuracy against API cost (dashed = Pareto frontier)", "API cost per 100,000 checks (USD, log)",
           "balanced accuracy, 11-part avg (%)")
    fig.tight_layout()
    paths.append(_save(fig, out / "3_accuracy_vs_cost.png"))

    # 4. total cost per system, base case, three views, with sensitivity range
    fig, ax = plt.subplots(figsize=(7.5, 4))
    base = res["cost"]["base"]
    # Views are not systems, so they get neutral greys (system colours stay reserved for systems).
    views = [("api_only", "API only", "#c7c7c7"), ("with_person", "with a person", "#7a7a7a"),
             ("with_llm", "with an LLM", "#3d3d3d")]
    xs = np.arange(len(systems))
    w = 0.26
    for i, (k, lab, col) in enumerate(views):
        vals = [base.get(s, {}).get(k, np.nan) for s in systems]
        ax.bar(xs + (i - 1) * w, vals, width=w - 0.02, color=col, label=lab)
        if k != "api_only":
            for j, s in enumerate(systems):
                g = [x[k] for x in res["cost"]["grid"] if x["system"] == s]
                if g:
                    ax.plot([xs[j] + (i - 1) * w] * 2, [min(g), max(g)], color="#191919", linewidth=1)
    ax.set_xticks(xs, [_label(s, res) for s in systems], fontsize=8)
    ax.set_yscale("symlog", linthresh=10)
    _style(ax, "4. Total cost per 100,000 checks, base case (lines = sensitivity range)", "", "USD (symlog)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    paths.append(_save(fig, out / "4_total_cost.png"))

    # 5. accuracy by document-length tercile
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s in systems:
        t = res["systems"][s].get("accuracy_by_tercile", {})
        keys = sorted(t)
        ax.plot([int(k) for k in keys], [t[k] * 100 for k in keys], color=COLORS[s], linewidth=2, marker="o",
                markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=_label(s, res))
    ax.set_xticks([0, 1, 2], ["short", "medium", "long"])
    _style(ax, "5. Accuracy by document-length tercile", "document length tercile (within part)", "balanced accuracy (%)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths.append(_save(fig, out / "5_accuracy_by_length.png"))

    # 6. latency distribution per system at concurrency 1
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for j, s in enumerate(systems):
        L = res["systems"][s]["latency"]["concurrency_1"]
        if not L["n"]:
            continue
        ax.plot([L["p50"], L["p99"]], [j, j], color=COLORS[s], linewidth=2)
        for q, mk in (("p50", "o"), ("p95", "D"), ("p99", "s")):
            ax.scatter([L[q]], [j], marker=mk, s=48, color=COLORS[s], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"p50 {L['p50']:.0f} · p95 {L['p95']:.0f} · p99 {L['p99']:.0f} ms", (L["p99"], j),
                    textcoords="offset points", xytext=(6, -3), fontsize=8, color=TEXT)
    ax.set_yticks(range(len(systems)), [_label(s, res) for s in systems], fontsize=8)
    ax.set_xscale("log")
    _style(ax, "6. Latency at concurrency 1 (circle p50, diamond p95, square p99)", "ms (log)", "")
    fig.tight_layout()
    paths.append(_save(fig, out / "6_latency.png"))
    return paths


def _save(fig, p: Path) -> Path:
    fig.savefig(p, dpi=150, facecolor="white")
    plt.close(fig)
    return p


def fmt(x, pct=False, d=3):
    if x is None:
        return "–"
    return f"{100 * x:.1f}%" if pct else f"{x:.{d}f}"


def summary_table(res: dict) -> str:
    S = [s for s in "ABCDE" if s in res["systems"]]
    sd = res["systems"]

    def row(name, f):
        return f"| {name} | " + " | ".join(f(sd[s]) for s in S) + " |"

    def ci_s(d):
        a, c = d.get("accuracy_11part"), d.get("accuracy_11part_ci") or [None, None]
        return f"{fmt(a, True)} ({fmt(c[0], True)}–{fmt(c[1], True)})" if a is not None else "–"

    base = res.get("cost", {}).get("base", {})
    lines = ["| Measure | " + " | ".join(f"{s} {sd[s]['name']}" for s in S) + " |",
             "|---|" + "---|" * len(S),
             row("Accuracy, 11-part average (95% CI)", ci_s),
             row("Accuracy, retrieved-document parts", lambda d: fmt(d.get("accuracy_retrieved_parts"), True)),
             row("ECE", lambda d: fmt(d.get("ece"))),
             row("Brier", lambda d: fmt(d.get("brier"))),
             row("Decision Score", lambda d: fmt(d.get("decision_score"), d=1)),
             row("p50 / p95 latency (ms)", lambda d: (f"{d['latency']['concurrency_1']['p50']:.0f} / "
                                                      f"{d['latency']['concurrency_1']['p95']:.0f}")
                 if d.get("latency", {}).get("concurrency_1", {}).get("n") else "–"),
             "| API cost per 100k checks | " + " | ".join(f"${base[s]['api_only']:,.2f}" if s in base else "–" for s in S) + " |",
             "| Cost per 100k with a person as second check | " + " | ".join(f"${base[s]['with_person']:,.0f}" if s in base else "–" for s in S) + " |",
             "| Cost per 100k with an LLM as second check | " + " | ".join(f"${base[s]['with_llm']:,.0f}" if s in base else "–" for s in S) + " |",
             row("Share automated at 2% slip", lambda d: fmt((d.get("automation") or {}).get("share_automated"), True)),
             row("Confident mistakes", lambda d: f"{d['confident_mistakes']['count']} ({fmt(d['confident_mistakes']['share_of_all'], True)})" if d.get("confident_mistakes") else "–"),
             row("Flip rate", lambda d: fmt((d.get("consistency") or {}).get("flip_rate"), True)),
             row("AUROC", lambda d: fmt(d.get("auroc"))),
             row("Integration score", lambda d: "see integration_log.yaml"),
             row("Answers from cache (stale)", lambda d: f"{d['run_health']['from_cache']} ({d['run_health']['stale']})")]
    return "\n".join(lines)


def worked_examples(cfg: Config, run_id: str, res: dict, k: int = 10) -> str:
    """Examples where systems disagree or a decision model was confidently wrong. Short excerpts only
    (CC BY-ND: never full rows in public write-ups)."""
    st = StateDB(cfg.runs_dir / run_id / "state.sqlite", readonly=True)
    rows = [r for r in result_rows(st, cfg) if r["phase"] == "main" and r["set_name"] == "test"]
    rm = json.loads((cfg.runs_dir / run_id / "run_manifest.json").read_text())
    st.close()
    man = {m["claim_id"]: m for m in load_manifest(cfg.home / rm["sample_manifest"]["path"])}
    by = {}
    for r in rows:
        by.setdefault(r["claim_id"], {})[r["system"]] = r["p_supported"]
    scored = []
    for cid, ps in by.items():
        y = man[cid]["label"]
        vals = [p for p in ps.values() if p is not None]
        if len(vals) < 2:
            continue
        conf_wrong = [s for s in "ABC" if ps.get(s) is not None and (ps[s] >= 0.5) != (y == 1) and max(ps[s], 1 - ps[s]) >= 0.95]
        spread = max(vals) - min(vals)
        scored.append((len(conf_wrong), spread, cid, conf_wrong))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    out = []
    for n_cw, spread, cid, cw in scored[:k]:
        m = man[cid]
        ps = by[cid]
        doc = m["doc"].replace("\n", " ")
        out.append(f"### {cid} ({m['part']}, gold: {'supported' if m['label'] else 'not supported'})\n\n"
                   f"> **Document (excerpt):** {doc[:300]}{'…' if len(doc) > 300 else ''}\n>\n"
                   f"> **Claim:** {m['claim'][:300]}\n\n"
                   + " · ".join(f"{s}: {'–' if ps.get(s) is None else f'{ps[s]:.2f}'}" for s in "ABCDE" if s in ps)
                   + f"\n\n_Reading:_ {'confidently wrong: ' + ', '.join(cw) if cw else 'systems disagree'} "
                   f"(spread {spread:.2f}). TODO: one-line human reading.\n")
    return "\n".join(out)


def build_report(cfg: Config, run_id: str) -> Path:
    d = cfg.runs_dir / run_id / "scores"
    res = json.loads((d / "scores.json").read_text())
    rep = cfg.runs_dir / run_id / "report"
    rep.mkdir(exist_ok=True)
    paths = charts(res, rep)
    dec = res.get("decision", {})
    hyp = res.get("hypotheses", {})
    md = [f"# Grounding checks with decision models: results for run {run_id}\n",
          "## Summary table\n", summary_table(res), "",
          "## Hypotheses\n", "```json", json.dumps(hyp, indent=2, default=str), "```", "",
          "## Decision rule\n", f"Recommended: **{dec.get('recommended')}** (robust: {dec.get('robust')}); "
          f"ranking with a person as second check: {dec.get('ranking_person_base')}; with an LLM: {dec.get('ranking_llm_base')}.",
          "", "```json", json.dumps(dec.get("eligibility"), indent=2), "```", "",
          "## Charts\n"] + [f"![{p.stem}]({p.name})" for p in paths] + [
          "", "## Worked examples\n", worked_examples(cfg, run_id, res)]
    out = rep / "results.md"
    out.write_text("\n".join(md))
    return out
