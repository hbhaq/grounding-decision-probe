"""Error overlap between systems on the main test set (exploratory).

Answers: do Jev (A) and Gemini (B) make different mistakes? If their errors
overlap heavily, running both and sending disagreements to review catches
only a small share of errors.

Run from the repository root:
    python results/main-20261210/analysis/error_overlap.py
Writes results/main-20261210/analysis/error_overlap.json.
"""
import json, itertools
import pandas as pd
import numpy as np

RUN = 'results/main-20261210/'
df = pd.read_csv(RUN + 'results.csv')
df = df[(df.phase == 'main') & (df.set == 'test') & (df.wording == 'A') & (df.valid == 1)]

def pivot(col):
    return df.pivot_table(index='claim_id', columns='system', values=col, aggfunc='first')

correct, prob = pivot('correct'), pivot('p_supported')
label = df.groupby('claim_id').label.first()

def pair(a, b):
    ids = correct[[a, b]].dropna().index
    ca, cb = correct.loc[ids, a] == 1, correct.loc[ids, b] == 1
    wa, wb = ~ca, ~cb
    both = int((wa & wb).sum()); dis = int((ca != cb).sum())
    pa, pb = prob.loc[ids, a], prob.loc[ids, b]
    ok = pa.notna() & pb.notna()
    # errors caught if every disagreement goes to review (exactly one side is wrong)
    union = int((wa | wb).sum())
    return dict(
        claims=len(ids), wrong_a=int(wa.sum()), wrong_b=int(wb.sum()), both_wrong=both,
        share_of_a_errors_shared=both / wa.sum(), share_of_b_errors_shared=both / wb.sum(),
        disagree=dis, disagree_rate=dis / len(ids),
        both_wrong_rate=both / len(ids),
        errors_caught_by_reviewing_disagreements=dis / union,
        errors_left_when_both_agree_and_are_wrong=both / union,
        kappa_of_correctness=float(_kappa(ca.values, cb.values)),
        p_supported_correlation=float(np.corrcoef(pa[ok], pb[ok])[0, 1]),
        both_wrong_by_label={str(k): int(v) for k, v in (wa & wb).groupby(label.loc[ids]).sum().items()},
    )

def _kappa(x, y):
    po = (x == y).mean(); px, py = x.mean(), y.mean()
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe)

systems = sorted(correct.columns)
out = {f'{a}|{b}': pair(a, b) for a, b in itertools.combinations(systems, 2)}
json.dump(out, open(RUN + 'analysis/error_overlap.json', 'w'), indent=2)
for k, v in out.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
