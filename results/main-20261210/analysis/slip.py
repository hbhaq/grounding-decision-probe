import csv,numpy as np,sys
sys.path.insert(0,'.')
from probe.scorer import metrics as M
rows=[r for r in csv.DictReader(open('results/main-20261210/results.csv')) if r['phase']=='main']
def vec(s,st):
    rr=sorted([r for r in rows if r['system']==s and r['set']==st],key=lambda r:r['claim_id'])
    return np.array([int(r['label']) for r in rr]),np.array([float(r['p_supported']) if r['valid']=='1' and r['p_supported']!='' else np.nan for r in rr])
for slip in (0.02,0.05,0.10,0.15):
    out=[]
    for s in 'ABCE':
        yt,pt=vec(s,'threshold'); y,p=vec(s,'test'); m=~np.isnan(pt)
        th=M.choose_thresholds(yt[m],pt[m],max_slip=slip,block_precision=0.95,min_n=20)
        a=M.automation(y,p,th['t_pass'],th['t_block'])
        out.append(f"{s}: pass {a['n_pass']/30:.1f}% (slip {a['slip']*100 if a['slip'] is not None else 0:.1f}%) + block {a['n_block']/30:.1f}% = {a['share_automated']*100:.1f}%")
    print(f"target {slip*100:.0f}% |", " | ".join(out))
