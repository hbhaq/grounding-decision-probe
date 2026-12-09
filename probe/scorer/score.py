"""probe score: every metric, interval, hypothesis test and the decision rule, from stored data only
(manual 27 to 32)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from ..config import SYSTEMS, Config
from ..runner.plan import SCORER_VERSION
from ..runner.state import StateDB
from . import metrics as M
from .data import result_rows

DECISION_SYSTEMS = ("A", "B", "C")


# --------------------------------------------------------------------------- bootstrap
class Bootstrap:
    """Stratified bootstrap within (part, label) over a fixed list of examples."""

    def __init__(self, parts: np.ndarray, y: np.ndarray, seed: int, B: int, chunk: int = 500):
        self.B, self.chunk, self.seed = B, chunk, seed
        keys = sorted(set(zip(parts.tolist(), y.tolist())))
        self.strata = [np.where((parts == k[0]) & (y == k[1]))[0] for k in keys]
        self.order = np.concatenate(self.strata)
        self.part_of_col = parts[self.order]

    def chunks(self):
        rng = np.random.default_rng(self.seed)
        done = 0
        while done < self.B:
            b = min(self.chunk, self.B - done)
            cols = [s[rng.integers(0, len(s), size=(b, len(s)))] for s in self.strata]
            yield np.concatenate(cols, axis=1)
            done += b


def bacc11_batch(y2, p2, part_cols, parts_list):
    pred = p2 >= 0.5
    res = []
    for pt in parts_list:
        m = part_cols == pt
        yy, pp = y2[:, m], pred[:, m]
        pos = yy == 1
        tpr = (pp & pos).sum(1) / np.maximum(pos.sum(1), 1)
        tnr = (~pp & ~pos).sum(1) / np.maximum((~pos).sum(1), 1)
        has_pos, has_neg = pos.any(1), (~pos).any(1)
        res.append(np.where(has_pos & has_neg, (tpr + tnr) / 2, np.where(has_pos, tpr, tnr)))
    return np.mean(res, axis=0)


def ci(arr, level=0.95):
    a = np.asarray(arr)
    a = a[~np.isnan(a)]
    if not len(a):
        return [None, None]
    lo = (1 - level) / 2
    return [float(np.quantile(a, lo)), float(np.quantile(a, 1 - lo))]


# --------------------------------------------------------------------------- main
def score_run(cfg: Config, run_id: str, out_dir: Path | None = None, B: int | None = None,
              scorer_version: str | None = None) -> dict:
    run_dir = cfg.runs_dir / run_id
    state = StateDB(run_dir / "state.sqlite", readonly=True)
    rows = result_rows(state, cfg)
    out_dir = out_dir or (run_dir / "scores")
    out_dir.mkdir(parents=True, exist_ok=True)
    B = B or cfg.raw["bootstrap_resamples"]
    seed = cfg.raw["bootstrap_seed"]
    systems = [s for s in SYSTEMS if s in state.meta("systems")]
    th_cfg = cfg.raw["thresholds"]
    cm = cfg.raw["cost_model"]

    by = defaultdict(dict)  # (phase) -> {(system, claim_id, wording, run): row}
    for r in rows:
        by[r["phase"]][(r["system"], r["claim_id"], r["wording"], r["run"])] = r
    main = by["main"]
    ex = {r["claim_id"]: r for r in rows}
    test_ids = sorted({cid for (s, cid, w, run), r in main.items() if r["set_name"] == "test"})
    thr_ids = sorted({cid for (s, cid, w, run), r in main.items() if r["set_name"] == "threshold"})
    y_test = np.array([ex[c]["label"] for c in test_ids])
    part_test = np.array([ex[c]["part"] for c in test_ids])
    grp_test = np.array([ex[c]["grp"] for c in test_ids])
    terc_test = np.array([ex[c]["length_tercile"] for c in test_ids])
    parts_list = sorted(set(part_test.tolist()))

    def pvec(s, ids, phase="main", wording="A", run=1, exclude=None):
        out = []
        for c in ids:
            r = by[phase].get((s, c, wording, run))
            if r is None or not r["valid"] or (exclude and exclude(r)):
                out.append(np.nan)
            else:
                out.append(r["p_supported"])
        return np.array(out, dtype=float)

    P = {s: pvec(s, test_ids) for s in systems}
    res: dict = {"run_id": run_id, "scorer_version": scorer_version or SCORER_VERSION, "bootstrap": {"B": B, "seed": seed},
                 "n_test": len(test_ids), "n_threshold": len(thr_ids), "systems": {}}

    # ---- per-system point estimates
    for s in systems:
        p = P[s]
        v = ~np.isnan(p)
        yv, pv_, partv = y_test[v], p[v], part_test[v]
        d: dict = {"name": cfg.system(s)["name"], "n_valid": int(v.sum()), "n": len(p)}
        all_rows = [r for k, r in main.items() if k[0] == s]
        n_invalid = sum(1 for r in all_rows if not r["valid"] and not r["missing"])
        n_missing = sum(1 for r in all_rows if r["missing"])
        d["invalid_rate"] = n_invalid / max(1, len(all_rows) - n_missing)
        d["missing_jobs"] = n_missing
        d["flag_over_2pct_invalid"] = d["invalid_rate"] > 0.02
        if v.sum():
            bp = M.bacc_by_part(yv, pv_, partv)
            d["accuracy_by_part"] = bp
            d["accuracy_11part"] = float(np.mean(list(bp.values())))
            d["accuracy_retrieved_parts"] = float(np.mean([bp[k] for k in bp if ex_group(rows, k) == "retrieved"]))
            d["accuracy_summary_parts"] = float(np.mean([bp[k] for k in bp if ex_group(rows, k) == "summaries"]))
            d["accuracy_without_ExpertQA"] = float(np.mean([bp[k] for k in bp if k != "ExpertQA"]))
            d["accuracy_plain"] = float(M.correct_at(yv, pv_).mean())
            d["accuracy_by_tercile"] = {str(t): M.balanced_accuracy(yv[terc_test[v] == t], pv_[terc_test[v] == t])
                                        for t in (0, 1, 2) if (terc_test[v] == t).any()}
            d["ece"] = M.ece_equal_count(yv, pv_)
            d["brier"] = M.brier(yv, pv_)
            d["brier_c"] = M.brier_c(yv, pv_)
            d["decision_score"] = M.decision_score(yv, pv_)
            d["auroc"] = M.auroc(yv, pv_)
            d["reliability"] = M.reliability_bins(yv, pv_)
            c = M.confidence(pv_)
            wrong = M.correct_at(yv, pv_) == 0
            cm_n = int((wrong & (c >= 0.95)).sum())
            d["confident_mistakes"] = {"count": cm_n, "share_of_all": cm_n / len(pv_),
                                       "share_of_wrong": cm_n / max(1, int(wrong.sum()))}
            # thresholds on the threshold set only
            pt = pvec(s, thr_ids)
            yt = np.array([ex[c]["label"] for c in thr_ids])
            vt = ~np.isnan(pt)
            th = M.choose_thresholds(yt[vt], pt[vt], th_cfg["max_slip"], th_cfg["block_precision"], th_cfg["min_examples"])
            d["thresholds"] = th
            auto = M.automation(y_test, p, th["t_pass"], th["t_block"])  # invalid counts as second check
            d["automation"] = auto
            d["automation_reweighted"] = [M.reweight(auto, pi) for pi in cm["pi"]["grid"]]
            d["automation_curve"] = M.automation_curve(y_test, p, th["t_block"])
            # 5-fold cross-validated thresholds on test (sensitivity, manual 28.7)
            d["automation_cv5"] = cv_thresholds(y_test, p, th_cfg, seed)
        res["systems"][s] = d

    # ---- latency (latency subset at concurrency 1; main at 4)
    for s in systems:
        lat1 = [r["latency_ms"] for k, r in by["latency"].items() if k[0] == s and r["valid"] and r["latency_ms"] is not None]
        lat4 = [r["latency_ms"] for k, r in main.items() if k[0] == s and r["valid"] and r["latency_ms"] is not None]
        lat4t = defaultdict(list)
        for k, r in main.items():
            if k[0] == s and r["valid"] and r["latency_ms"] is not None:
                lat4t[r["length_tercile"]].append(r["latency_ms"])
        res["systems"][s]["latency"] = {
            "concurrency_1": pcts(lat1), "concurrency_4": pcts(lat4),
            "concurrency_4_by_tercile": {str(t): pcts(v) for t, v in sorted(lat4t.items())},
            "retries_per_job": float(np.mean([r["retries"] or 0 for k, r in main.items() if k[0] == s])) if main else None,
        }

    # ---- cost per check (billed tokens on our test examples, main phase)
    for s in systems:
        costs = [r["cost_usd"] for k, r in main.items() if k[0] == s and r["set_name"] == "test" and r["cost_usd"] is not None
                 and r["valid"]]
        res["systems"][s]["cost_per_check"] = float(np.mean(costs)) if costs else None
        res["systems"][s]["input_tokens_mean"] = float(np.mean([r["input_tokens"] for k, r in main.items()
                                                                if k[0] == s and r["input_tokens"] is not None] or [np.nan]))

    # ---- consistency and wording
    cons_ids = sorted({c for (s, c, w, run) in by["consistency"]})
    word_ids = sorted({c for (s, c, w, run) in by["wording"]})
    for s in systems:
        if cons_ids:
            runs = [pvec(s, cons_ids, "main", "A", 1), pvec(s, cons_ids, "consistency", "A", 2),
                    pvec(s, cons_ids, "consistency", "A", 3)]
            R = np.vstack(runs)
            ok = ~np.isnan(R).any(0)
            preds = R[:, ok] >= 0.5
            flips = (preds.any(0) & ~preds.all(0))
            mad = np.mean([np.abs(R[0, ok] - R[1, ok]), np.abs(R[0, ok] - R[2, ok]), np.abs(R[1, ok] - R[2, ok])]) if ok.any() else None
            res["systems"][s]["consistency"] = {"n": int(ok.sum()), "flip_rate": float(flips.mean()) if ok.any() else None,
                                                "mean_abs_change_p": float(mad) if mad is not None else None}
        if word_ids:
            pa, pb = pvec(s, word_ids, "main", "A", 1), pvec(s, word_ids, "wording", "B", 1)
            yw = np.array([ex[c]["label"] for c in word_ids])
            ok = ~np.isnan(pa) & ~np.isnan(pb)
            if ok.any():
                res["systems"][s]["wording"] = {
                    "n": int(ok.sum()),
                    "accuracy_A": M.balanced_accuracy(yw[ok], pa[ok]), "accuracy_B": M.balanced_accuracy(yw[ok], pb[ok]),
                    "accuracy_diff_B_minus_A": M.balanced_accuracy(yw[ok], pb[ok]) - M.balanced_accuracy(yw[ok], pa[ok]),
                    "changed_labels": float(((pa[ok] >= 0.5) != (pb[ok] >= 0.5)).mean())}

    # ---- run health and cache reuse
    for s in systems:
        srows = [r for r in rows if r["system"] == s and r["phase"] in ("main", "latency", "consistency", "wording")]
        res["systems"][s]["run_health"] = {
            "rows": len(srows), "from_cache": sum(1 for r in srows if r["source"] == "cache"),
            "stale": sum(1 for r in srows if r["stale"]),
            "share_stale": sum(1 for r in srows if r["stale"]) / max(1, len(srows)),
            "protocol_failures": sum(1 for r in srows if r["job_state"] == "protocol_failure"),
            "after_pause": sum(1 for r in srows if r["paused_before"]),
        }

    # ---- bootstrap: per-system intervals and paired differences
    boot_systems = [s for s in systems if res["systems"][s].get("accuracy_11part") is not None]
    allvalid = np.ones(len(test_ids), bool)
    for s in boot_systems:
        allvalid &= ~np.isnan(P[s])
    bs = Bootstrap(part_test[allvalid], y_test[allvalid], seed, B)
    ids_all = np.where(allvalid)[0]
    acc_b = {s: [] for s in boot_systems}
    ece_b = {s: [] for s in boot_systems}
    brier_b = {s: [] for s in boot_systems}
    auc_b = {s: [] for s in boot_systems}
    share_b = {s: [] for s in boot_systems}
    for idx in bs.chunks():
        cols = ids_all[idx]
        y2 = y_test[cols]
        for s in boot_systems:
            p2 = P[s][cols]
            acc_b[s].append(bacc11_batch(y2, p2, bs.part_of_col, parts_list))
            ece_b[s].append(M.ece_equal_count_batch(y2, p2))
            brier_b[s].append(((p2 - y2) ** 2).mean(1))
            auc_b[s].append(M.auroc_batch(y2, p2))
            th = res["systems"][s]["thresholds"]
            passed = (p2 >= th["t_pass"]) if th["t_pass"] is not None else np.zeros_like(p2, bool)
            blocked = ((p2 <= th["t_block"]) if th["t_block"] is not None else np.zeros_like(p2, bool)) & ~passed
            share_b[s].append((passed | blocked).mean(1))
    for d in (acc_b, ece_b, brier_b, auc_b, share_b):
        for s in d:
            d[s] = np.concatenate(d[s])
    res["paired_set"] = {"n": int(allvalid.sum()), "note": "examples answered validly by every system"}
    for s in boot_systems:
        sd = res["systems"][s]
        # intervals over the system's own valid examples
        own = ~np.isnan(P[s])
        bo = Bootstrap(part_test[own], y_test[own], seed, B)
        ids = np.where(own)[0]
        acc_own = np.concatenate([bacc11_batch(y_test[ids[i]], P[s][ids[i]], bo.part_of_col, parts_list)
                                  for i in bo.chunks()])
        sd["accuracy_11part_ci"] = ci(acc_own)
        sd["ece_ci"] = ci(ece_b[s])
        sd["brier_ci"] = ci(brier_b[s])
        sd["auroc_ci"] = ci(auc_b[s])
        sd["share_automated_ci"] = ci(share_b[s])
        sd["accuracy_11part_on_paired_set"] = float(np.mean(acc_b[s]))

    def paired(a, b, arr):
        return arr[a] - arr[b]

    comps: dict = {}
    for a in boot_systems:
        for b in boot_systems:
            if a < b:
                da = paired(a, b, acc_b) * 100
                de = paired(a, b, ece_b)
                ya = y_test[allvalid]
                comps[f"{a}-{b}"] = {
                    "accuracy_diff_points": float(np.mean(da)), "accuracy_diff_ci95": ci(da),
                    "accuracy_diff_ci90": ci(da, 0.90), "ece_diff": float(np.mean(de)), "ece_diff_ci95": ci(de),
                    "mcnemar": M.mcnemar_exact(ya, P[a][allvalid], P[b][allvalid]),
                    "delong": M.delong(ya, P[a][allvalid], P[b][allvalid]),
                }
    res["comparisons"] = comps

    # ---- hypotheses
    hyp: dict = {}
    pvals = {}
    if "E" in boot_systems:
        for s in DECISION_SYSTEMS:
            if s in boot_systems:
                d = (acc_b[s] - acc_b["E"]) * 100
                p_lo, p_hi = float(np.mean(d <= -2)), float(np.mean(d >= 2))
                c90 = ci(d, 0.90)
                hyp[f"H1_{s}"] = {"diff_points": float(np.mean(d)), "ci90": c90,
                                  "supported": bool(c90[0] is not None and c90[0] > -2 and c90[1] < 2),
                                  "inconclusive": bool(c90[0] is not None and (c90[0] < -2 < c90[1] or c90[0] < 2 < c90[1])),
                                  "p_tost": max(p_lo, p_hi)}
                pvals[f"H1_{s}"] = max(p_lo, p_hi)
    if "C" in boot_systems and "D" in boot_systems:
        de = ece_b["C"] - ece_b["D"]
        da = (acc_b["C"] - acc_b["D"]) * 100
        p_ece = float(min(1.0, 2 * min(np.mean(de >= 0), np.mean(de <= 0))))
        p_acc = float(np.mean(da <= -1))
        hyp["H2"] = {"ece_diff_C_minus_D": float(np.mean(de)), "ece_diff_ci95": ci(de),
                     "accuracy_diff_points": float(np.mean(da)), "accuracy_diff_ci95": ci(da),
                     "supported": bool(ci(de)[1] is not None and ci(de)[1] < 0 and ci(da)[0] > -1),
                     "p_ece": p_ece, "p_accuracy_noninferior": p_acc}
        pvals["H2_ece"] = p_ece
        pvals["H2_accuracy"] = p_acc
    h3 = {}
    for s in DECISION_SYSTEMS:
        if s in res["systems"] and res["systems"][s].get("ece") is not None:
            sd = res["systems"][s]
            h3[s] = {"ece": sd["ece"], "share_automated": sd["automation"]["share_automated"],
                     "meets": bool(sd["ece"] <= 0.05 and (sd["automation"]["share_automated"] or 0) >= 0.70)}
    hyp["H3"] = {"per_system": h3, "supported": any(v["meets"] for v in h3.values())}
    hyp["holm_adjusted"] = M.holm(pvals) if pvals else {}

    # ---- cost model
    res["cost"] = cost_model(cfg, res, P, y_test, systems)
    api_rank = sorted([s for s in systems if res["systems"][s]["cost_per_check"] is not None],
                      key=lambda s: res["systems"][s]["cost_per_check"])
    tot_rank = sorted([s for s in systems if s in res["cost"]["base"]], key=lambda s: res["cost"]["base"][s]["with_person"])
    differs = [f"{a}/{b}" for i, a in enumerate(api_rank) for b in api_rank[i + 1:]
               if a in tot_rank and b in tot_rank and tot_rank.index(a) > tot_rank.index(b)]
    hyp["H4"] = {"rank_by_api_price": api_rank, "rank_by_total_cost_person": tot_rank, "pairs_reordered": differs,
                 "supported": bool(differs)}
    res["hypotheses"] = hyp

    # ---- decision rule
    res["decision"] = decision_rule(cfg, res, systems)

    # ---- sensitivity
    res["sensitivity"] = sensitivity(cfg, rows, by, test_ids, y_test, part_test, systems, res, pvec)

    # ---- contamination check
    if "A" in res["systems"] and res["systems"]["A"].get("accuracy_11part") is not None:
        res["contamination_check"] = {"jev_1_14_11part": res["systems"]["A"]["accuracy_11part"],
                                      "jev_1_13_published": 0.787}

    (out_dir / "scores.json").write_text(json.dumps(res, indent=2, sort_keys=True, default=_json_default))
    write_per_system_tables(cfg, by, out_dir, res, systems)
    state.close()
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def ex_group(rows, part):
    for r in rows:
        if r["part"] == part:
            return r["grp"]
    return None


def pcts(v):
    if not v:
        return {"n": 0, "p50": None, "p95": None, "p99": None}
    a = np.array(v)
    return {"n": len(a), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99))}


def cv_thresholds(y, p, th_cfg, seed, k=5) -> dict:
    v = ~np.isnan(p)
    idx = np.where(v)[0]
    rng = np.random.default_rng(seed + 1)
    folds = np.array_split(rng.permutation(idx), k)
    passed = blocked = 0
    slips = 0
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        th = M.choose_thresholds(y[train], p[train], th_cfg["max_slip"], th_cfg["block_precision"], th_cfg["min_examples"])
        a, b = M.gate(p[test], th["t_pass"], th["t_block"])
        passed += a.sum()
        blocked += b.sum()
        slips += (a & (y[test] == 0)).sum()
    n = len(p)
    return {"share_automated": float((passed + blocked) / n), "slip": float(slips / passed) if passed else None}


def cost_model(cfg: Config, res: dict, P: dict, y: np.ndarray, systems: list[str]) -> dict:
    cm = cfg.raw["cost_model"]
    N = cm["n_checks"]
    llm = cm["llm_second_check_system"]
    c_llm = res["systems"].get(llm, {}).get("cost_per_check")
    pE = P.get(llm)

    def views(s, c_review, c_slip, pi):
        sd = res["systems"][s]
        cpc = sd.get("cost_per_check")
        if cpc is None or "automation" not in sd:
            return None
        rw = M.reweight(sd["automation"], pi)
        api = N * cpc
        person = api + N * (1 - rw["share_automated"]) * c_review + N * rw["pass_share"] * (rw["slip"] or 0) * c_slip
        out = {"api_only": api, "with_person": person, "auto_pi": rw["share_automated"], "slip_pi": rw["slip"]}
        if s == llm or c_llm is None or pE is None:
            out["with_llm"] = person  # for the LLM itself, the second check is a person
            return out
        th = sd["thresholds"]
        passed, blocked = M.gate(P[s], th["t_pass"], th["t_block"])
        esc = ~(passed | blocked)
        e_yes = ~np.isnan(pE) & (pE >= 0.5)
        uns = y == 0
        slip_total_uns = ((passed | (esc & e_yes)) & uns).sum() / max(1, uns.sum())
        out["with_llm"] = api + N * (1 - rw["share_automated"]) * c_llm + N * pi * slip_total_uns * c_slip
        return out

    base = {}
    grid = []
    for s in systems:
        v = views(s, cm["c_review"]["base"], cm["c_slip"]["base"], cm["pi"]["base"])
        if v:
            base[s] = v
    for cr in cm["c_review"]["grid"]:
        for cs in cm["c_slip"]["grid"]:
            for pi in cm["pi"]["grid"]:
                for s in systems:
                    v = views(s, cr, cs, pi)
                    if v:
                        grid.append({"system": s, "c_review": cr, "c_slip": cs, "pi": pi, **v})
    return {"N": N, "base": base, "grid": grid,
            "base_parameters": {"c_review": cm["c_review"]["base"], "c_slip": cm["c_slip"]["base"], "pi": cm["pi"]["base"]}}


def decision_rule(cfg: Config, res: dict, systems: list[str]) -> dict:
    dr = cfg.raw["decision_rule"]
    elig = {}
    for s in systems:
        sd = res["systems"][s]
        p95 = sd.get("latency", {}).get("concurrency_1", {}).get("p95")
        slip_hi = (sd.get("automation") or {}).get("slip_wilson", (None, None))[1]
        reasons = []
        if p95 is None or p95 > dr["max_p95_latency_ms"]:
            reasons.append(f"p95 latency {p95} ms")
        if sd.get("invalid_rate", 1) > dr["max_invalid_rate"]:
            reasons.append(f"invalid rate {sd.get('invalid_rate'):.3%}")
        if slip_hi is None:
            reasons.append("no pass line meets the slip target on the threshold set")
        elif slip_hi > dr["max_slip_upper"]:
            reasons.append(f"slip upper 95% bound {slip_hi:.3f}")
        if not dr["licence_ok"].get(s, False):
            reasons.append("licence")
        elig[s] = {"eligible": not reasons, "reasons": reasons}
    eligible = [s for s in systems if elig[s]["eligible"] and s in res["cost"]["base"]]
    ranked = sorted(eligible, key=lambda s: res["cost"]["base"][s]["with_person"])
    tie = None
    integ = load_integration_scores(cfg)
    if len(ranked) >= 2:
        a, b = ranked[0], ranked[1]
        ca, cb = res["cost"]["base"][a]["with_person"], res["cost"]["base"][b]["with_person"]
        if cb <= ca * (1 + dr["tie_within"]):
            key = lambda s: (res["systems"][s]["ece"], -(integ.get(s) or 0))  # noqa: E731
            winner = min((a, b), key=key)
            tie = {"between": [a, b], "winner": winner, "rule": "lower ECE, then higher integration score"}
            ranked = [winner] + [s for s in ranked if s != winner]
    wins = defaultdict(int)
    combos = [g for g in res["cost"]["grid"] if abs(g["pi"] - 0.20) < 1e-9 and g["system"] in eligible]
    by_combo = defaultdict(list)
    for g in combos:
        by_combo[(g["c_review"], g["c_slip"])].append(g)
    for k, gs in by_combo.items():
        wins[min(gs, key=lambda g: g["with_person"])["system"]] += 1
    first = ranked[0] if ranked else None
    return {"eligibility": elig, "ranking_person_base": ranked, "tie_break": tie, "recommended": first,
            "robust": bool(first and wins[first] >= 6), "wins_of_9": dict(wins),
            "ranking_llm_base": sorted(eligible, key=lambda s: res["cost"]["base"][s]["with_llm"])}


def load_integration_scores(cfg: Config) -> dict:
    p = cfg.home / "integration_log.yaml"
    if not p.exists():
        return {}
    d = yaml.safe_load(p.read_text()) or {}
    return {s: (v or {}).get("score") for s, v in (d.get("systems") or {}).items()}


def sensitivity(cfg, rows, by, test_ids, y, part, systems, res, pvec) -> dict:
    out = {}
    for s in systems:
        d = {}
        for name, excl in (("excluding_stale", lambda r: r["stale"]),
                           ("excluding_after_pause", lambda r: r["paused_before"])):
            p = pvec(s, test_ids, exclude=excl)
            v = ~np.isnan(p)
            if v.any():
                d[name] = {"n": int(v.sum()), "accuracy_11part": float(np.mean(list(M.bacc_by_part(y[v], p[v], part[v]).values()))),
                           "ece": M.ece_equal_count(y[v], p[v])}
        out[s] = d
    return out


def write_per_system_tables(cfg, by, out_dir, res, systems):
    for s in systems:
        th = res["systems"][s].get("thresholds") or {}
        path = out_dir / f"main_{s}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["claim_id", "part", "label", "system", "p_supported", "correct_at_0.5", "decision",
                        "latency_ms", "cost_usd", "model_id_returned", "source"])
            for (sy, cid, wd, run), r in sorted(by["main"].items()):
                if sy != s or r["set_name"] != "test":
                    continue
                p = r["p_supported"]
                if p is None:
                    dec, corr = "second check", ""
                else:
                    corr = "yes" if (p >= 0.5) == (r["label"] == 1) else "no"
                    dec = ("pass" if th.get("t_pass") is not None and p >= th["t_pass"] else
                           "block" if th.get("t_block") is not None and p <= th["t_block"] else "second check")
                w.writerow([cid, r["part"], r["label"], s, "" if p is None else repr(p), corr, dec, r["latency_ms"],
                            r["cost_usd"], r["model_id_returned"], r["source"]])
