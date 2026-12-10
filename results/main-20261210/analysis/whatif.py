import csv,json,numpy as np,sys
sys.path.insert(0,'.')
from probe.scorer import metrics as M
from sklearn.isotonic import IsotonicRegression
rows=[r for r in csv.DictReader(open('results/main-20261210/results.csv')) if r['phase']=='main']
def vec(s,st):
    rr=sorted([r for r in rows if r['system']==s and r['set']==st],key=lambda r:r['claim_id'])
    return (np.array([int(r['label']) for r in rr]),np.array([float(r['p_supported']) if r['valid']=='1' and r['p_supported']!='' else np.nan for r in rr]),
            np.array([r['dataset'] for r in rr]),np.array([float(r['cost_usd'] or 0) for r in rr]))
V={(s,st):vec(s,st) for s in 'ABCE' for st in ('test','threshold')}
R={}
def auto(yt,pt,y,p,slip=0.02,bp=0.95):
    m=~np.isnan(pt); th=M.choose_thresholds(yt[m],pt[m],max_slip=slip,block_precision=bp,min_n=20)
    a=M.automation(y,p,th['t_pass'],th['t_block']); a['th']=th; return a
# 1 slip sweep
targets=[0.01,0.02,0.03,0.05,0.075,0.10,0.15,0.20]
R['slip_sweep']={s:[] for s in 'ABCE'}
for s in 'ABCE':
    yt,pt,_,_=V[(s,'threshold')]; y,p,_,_=V[(s,'test')]
    for t in targets:
        a=auto(yt,pt,y,p,slip=t); R['slip_sweep'][s].append(dict(target=t,share=a['share_automated'],pass_=a['n_pass']/len(y),block=a['n_block']/len(y),slip=a['slip']))
# 2 block precision sweep
R['block_sweep']={s:[] for s in 'ABCE'}
for s in 'ABCE':
    yt,pt,_,_=V[(s,'threshold')]; y,p,_,_=V[(s,'test')]
    for bp in (0.98,0.95,0.90,0.85,0.80):
        a=auto(yt,pt,y,p,slip=0.02,bp=bp); R['block_sweep'][s].append(dict(bp=bp,block=a['n_block']/len(y),prec=1-(a['false_block_rate'] or 0) if a['n_block'] else None))
# 3 prevalence: reweight test automation with thresholds chosen on reweighted threshold set
def choose_pass_pi(y,p,pi,slip):
    best=None
    for t in np.unique(p[~np.isnan(p)]):
        m=p>=t
        if m.sum()<20: continue
        fpr=(m&(y==0)).sum()/(y==0).sum(); tpr=(m&(y==1)).sum()/(y==1).sum(); pas=pi*fpr+(1-pi)*tpr
        if pas>0 and pi*fpr/pas<=slip: return float(t)
    return None
R['prev']={s:{} for s in 'ABCE'}
for s in 'ABCE':
    yt,pt,_,_=V[(s,'threshold')]; y,p,_,_=V[(s,'test')]
    for pi in (0.05,0.10,0.20,0.30,0.48):
        for slip in (0.02,0.05):
            t=choose_pass_pi(yt,pt,pi,slip)
            if t is None: R['prev'][s][f"{pi}|{slip}"]=dict(pass_=0.0,slip=None); continue
            m=(p>=t)&~np.isnan(p); fpr=(m&(y==0)).sum()/(y==0).sum(); tpr=(m&(y==1)).sum()/(y==1).sum(); pas=pi*fpr+(1-pi)*tpr
            R['prev'][s][f"{pi}|{slip}"]=dict(pass_=float(pas),slip=float(pi*fpr/pas) if pas else None,t=t)
# 4 cost grid winners
sc=json.load(open('results/main-20261210/scores/scores.json'))
g=sc['cost']['grid']; keyf=lambda r:(r['c_review'],r['c_slip'],r['pi'])
from collections import defaultdict
cells=defaultdict(dict)
for r in g: cells[keyf(r)][r['system']]=r['with_person']
R['cost_cells']=[dict(c_review=k[0],c_slip=k[1],pi=k[2],winner=min(v,key=v.get),costs=v) for k,v in sorted(cells.items())]
# 5 combinations
yA,pA,part,cA=V[('A','test')]; _,pB,_,cB=V[('B','test')]; _,pC,_,_=V[('C','test')]; _,pE,_,cE=V[('E','test')]
ytA,ptA,_,_=V[('A','threshold')]; _,ptB,_,_=V[('B','threshold')]; _,ptE,_,_=V[('E','threshold')]
y=yA
def acc11(p): pp=p.copy(); bad=np.isnan(pp); pp[bad]=1-y[bad]; return float(np.mean(list(M.bacc_by_part(y,pp,part).values())))
pB_f=np.where(np.isnan(pB),pA,pB); ptB_f=np.where(np.isnan(ptB),ptA,ptB)
ens=(pA+pB_f)/2; ens_t=(ptA+ptB_f)/2
a=auto(ytA,ens_t,y,ens)
R['ensemble_AB']=dict(acc=acc11(ens),ece=M.ece_equal_count(y,ens),auroc=M.auroc(y,ens),share=a['share_automated'],pass_=a['n_pass']/3000,block=a['n_block']/3000,slip=a['slip'],cost100k=(cA.mean()+cB.mean())*1e5)
for t in (0.05,0.10): aa=auto(ytA,ens_t,y,ens,slip=t); R['ensemble_AB'][f'share_{t}']=aa['share_automated']
agree=((pA>=0.5)==(pB_f>=0.5))
R['agree_AB']=dict(rate=float(agree.mean()),acc_when_agree=float(((pA>=0.5)==(y==1))[agree].mean()),acc_when_disagree_A=float(((pA>=0.5)==(y==1))[~agree].mean()))
lab=np.vstack([(x>=0.5) for x in (pA,pB_f,pC,pE)]); all4=(lab.all(0)|(~lab).all(0))
R['agree_all4']=dict(rate=float(all4.mean()),acc=float((lab[0]==(y==1))[all4].mean()))
# cascade: A decides when confident (p<=lo or p>=hi), else ask E
res=[]
for band in (0.1,0.2,0.3,0.4):
    lo,hi=band,1-band; mid=(pA>lo)&(pA<hi)
    pc=np.where(mid,pE,pA); res.append(dict(band=f"{lo:.1f}-{hi:.1f}",escalated=float(mid.mean()),acc=acc11(pc),cost100k=(cA.mean()+cE[mid].sum()/3000)*1e5))
R['cascade_A_to_E']=res
# 6 recalibrated thresholds
R['recal']={}
for s in 'ACE':
    yt,pt,_,_=V[(s,'threshold')]; yy,p,_,_=V[(s,'test')]
    iso=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1).fit(pt,yt)
    out={}
    for t in (0.02,0.05,0.10):
        a=auto(yt,iso.predict(pt),yy,iso.predict(p),slip=t); out[str(t)]=dict(share=a['share_automated'],pass_=a['n_pass']/3000,block=a['n_block']/3000,slip=a['slip'])
    R['recal'][s]=out
json.dump(R,open('results/main-20261210/analysis/whatif.json','w'),indent=1,default=float)
print(json.dumps({k:R[k] for k in ('ensemble_AB','agree_AB','agree_all4','cascade_A_to_E','recal')},indent=0,default=float)[:3000])
for s in 'ABCE': print(s,[(k,round(v['pass_']*100,1)) for k,v in R['prev'][s].items()])
for s in 'ABCE': print(s,[(b['bp'],round(b['block']*100,1),round(b['prec']*100,1) if b['prec'] else None) for b in R['block_sweep'][s]])
from collections import Counter; print(Counter(c['winner'] for c in R['cost_cells']))
