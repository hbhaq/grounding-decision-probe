"""Metric definitions (manual 27). Plain numpy; checked against hand calculations in tests."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def balanced_accuracy(y: np.ndarray, p: np.ndarray, t: float = 0.5) -> float:
    pred = p >= t
    pos, neg = y == 1, y == 0
    tpr = pred[pos].mean() if pos.any() else np.nan
    tnr = (~pred[neg]).mean() if neg.any() else np.nan
    return float(np.nanmean([tpr, tnr]))


def bacc_by_part(y, p, part) -> dict:
    return {str(k): balanced_accuracy(y[part == k], p[part == k]) for k in sorted(set(part.tolist()))}


def confidence(p):
    return np.maximum(p, 1 - p)


def correct_at(y, p, t=0.5):
    return ((p >= t).astype(int) == y).astype(float)


def ece_equal_count(y, p, n_bins: int = 15) -> float:
    """ECE with equal-count bins over confidence c = max(p, 1-p), correctness at 0.5."""
    c = confidence(p)
    a = correct_at(y, p)
    order = np.argsort(c, kind="mergesort")
    n = len(c)
    total = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            total += len(idx) / n * abs(a[idx].mean() - c[idx].mean())
    return float(total)


def ece_equal_count_batch(y2, p2, n_bins: int = 15) -> np.ndarray:
    """Row-wise ECE for bootstrap matrices (B x N)."""
    c = np.maximum(p2, 1 - p2)
    a = (((p2 >= 0.5).astype(int)) == y2).astype(float)
    order = np.argsort(c, axis=1, kind="mergesort")
    cs = np.take_along_axis(c, order, 1)
    as_ = np.take_along_axis(a, order, 1)
    n = c.shape[1]
    out = np.zeros(c.shape[0])
    for chunk in np.array_split(np.arange(n), n_bins):
        if len(chunk):
            out += len(chunk) / n * np.abs(as_[:, chunk].mean(1) - cs[:, chunk].mean(1))
    return out


def reliability_bins(y, p, n_bins: int = 10) -> list[dict]:
    """10 fixed-width bins of confidence (the AA Decision Index construction)."""
    c = confidence(p)
    a = correct_at(y, p)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (c >= lo) & ((c < hi) if i < n_bins - 1 else (c <= hi))
        out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                    "accuracy": float(a[m].mean()) if m.any() else None,
                    "mean_confidence": float(c[m].mean()) if m.any() else None})
    return out


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def brier_c(y, p) -> float:
    return float(np.mean((confidence(p) - correct_at(y, p)) ** 2))


def decision_score(y, p) -> float:
    acc = float(correct_at(y, p).mean())
    return 50 * (1 + acc - brier_c(y, p))


def auroc(y, p) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_batch(y2, p2) -> np.ndarray:
    r = stats.rankdata(p2, axis=1)
    pos = y2 == 1
    n1 = pos.sum(1)
    n0 = (~pos).sum(1)
    return ((r * pos).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def delong(y, p1, p2) -> dict:
    """DeLong's test for two correlated AUROCs (fast midrank version)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def comps(p):
        x, yv = p[pos], p[neg]
        tx = stats.rankdata(x)
        ty = stats.rankdata(yv)
        tz = stats.rankdata(np.concatenate([x, yv]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v01 = (tz[:m] - tx) / n
        v10 = 1 - (tz[m:] - ty) / m
        return auc, v01, v10

    a1, v01a, v10a = comps(p1)
    a2, v01b, v10b = comps(p2)
    s01 = np.cov(np.vstack([v01a, v01b]))
    s10 = np.cov(np.vstack([v10a, v10b]))
    s = s01 / m + s10 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (a1 - a2) / math.sqrt(var) if var > 0 else 0.0
    return {"auc1": float(a1), "auc2": float(a2), "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def mcnemar_exact(y, p1, p2) -> dict:
    c1 = correct_at(y, p1).astype(bool)
    c2 = correct_at(y, p2).astype(bool)
    b = int((c1 & ~c2).sum())
    c = int((~c1 & c2).sum())
    pv = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_first_correct": b, "only_second_correct": c, "p": float(pv)}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------- thresholds
def choose_thresholds(y, p, max_slip=0.02, block_precision=0.95, min_n=20) -> dict:
    """t_pass: smallest t with >= min_n passed and unsupported share among p >= t <= max_slip.
    t_block: largest t with >= min_n blocked and unsupported share among p <= t >= block_precision."""
    cands = np.unique(p)
    t_pass = None
    for t in cands:  # ascending
        m = p >= t
        if m.sum() >= min_n and (y[m] == 0).mean() <= max_slip:
            t_pass = float(t)
            break
    t_block = None
    for t in cands[::-1]:  # descending
        m = p <= t
        if m.sum() >= min_n and (y[m] == 0).mean() >= block_precision:
            t_block = float(t)
            break
    note = None
    if t_pass is not None and t_block is not None and t_block >= t_pass:
        # Overlapping zones: keep the pass line, move the block line below it.
        below = cands[cands < t_pass]
        t_block = float(below.max()) if len(below) else None
        note = "block line moved below the pass line (zones overlapped)"
    return {"t_pass": t_pass, "t_block": t_block, "note": note}


def gate(p, t_pass, t_block):
    """Returns boolean arrays (passed, blocked). NaN p (invalid) is neither: it goes to a second check."""
    valid = ~np.isnan(p)
    passed = valid & (p >= t_pass) if t_pass is not None else np.zeros(len(p), bool)
    blocked = valid & (p <= t_block) if t_block is not None else np.zeros(len(p), bool)
    blocked &= ~passed
    return passed, blocked


def automation(y, p, t_pass, t_block) -> dict:
    passed, blocked = gate(p, t_pass, t_block)
    n = len(p)
    auto = passed | blocked
    k_slip = int((passed & (y == 0)).sum())
    n_pass = int(passed.sum())
    n_block = int(blocked.sum())
    fb = int((blocked & (y == 1)).sum())
    valid_auto = auto & ~np.isnan(p)
    acc_auto = float(((passed & (y == 1)) | (blocked & (y == 0)))[valid_auto].mean()) if valid_auto.any() else None
    share = auto.mean() if n else None
    out = {
        "n": n, "n_pass": n_pass, "n_block": n_block, "share_automated": float(share) if share is not None else None,
        "share_automated_wilson": wilson(int(auto.sum()), n), "slip": k_slip / n_pass if n_pass else None,
        "slip_wilson": wilson(k_slip, n_pass), "false_block_rate": fb / n_block if n_block else None,
        "accuracy_on_automated": acc_auto,
        "pass_rate_unsupported": float(passed[y == 0].mean()) if (y == 0).any() else None,
        "pass_rate_supported": float(passed[y == 1].mean()) if (y == 1).any() else None,
        "block_rate_unsupported": float(blocked[y == 0].mean()) if (y == 0).any() else None,
        "block_rate_supported": float(blocked[y == 1].mean()) if (y == 1).any() else None,
    }
    return out


def reweight(auto: dict, pi: float) -> dict:
    """Prevalence-reweighted slip, pass share and share automated for a share pi of unsupported claims."""
    fpr, tpr = auto["pass_rate_unsupported"] or 0.0, auto["pass_rate_supported"] or 0.0
    bu, bs = auto["block_rate_unsupported"] or 0.0, auto["block_rate_supported"] or 0.0
    pass_pi = pi * fpr + (1 - pi) * tpr
    slip = pi * fpr / pass_pi if pass_pi > 0 else None
    auto_pi = pi * (fpr + bu) + (1 - pi) * (tpr + bs)
    return {"pi": pi, "pass_share": pass_pi, "slip": slip, "share_automated": auto_pi}


def automation_curve(y, p, t_block, n_points: int = 200) -> list[dict]:
    qs = np.unique(np.quantile(p[~np.isnan(p)], np.linspace(0, 1, n_points)))
    out = []
    for t in qs:
        a = automation(y, p, float(t), t_block)
        out.append({"t_pass": float(t), "share_automated": a["share_automated"], "slip": a["slip"]})
    return out


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, pv) in enumerate(items):
        running = max(running, min(1.0, (m - i) * pv))
        adj[k] = running
    return adj
