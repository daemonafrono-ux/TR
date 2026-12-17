"""Hold out each seed. Select a width schedule with an explicit layer rank limit.
No model fitting. Only policy choices transfer between seeds. Bases are seed-local.
"""
from pathlib import Path
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parents[1]/'results'/'capacity'
data=pd.read_csv(out/'wide_groups.csv',dtype={'batch':str})
cap=427776
base=22272+192*(4*16+3)
def select(scores,cost,choices_k):
    # The number of discrete possible total costs stays small.
    opts={base:(0,())}
    for g in sorted(cost):
        other={}
        for k in choices_k:
            for budget,(val,choices) in opts.items():
                nxt=budget+k*cost[g]
                if nxt>cap:
                    continue
                cand=(val+scores[g,k],choices+(k,))
                if nxt not in other or cand>other[nxt]:
                    other[nxt]=cand
        opts=other
    m=max(opts,key=lambda x:(opts[x][0],-x))
    return m,dict(zip(sorted(cost),opts[m][1]))
def summarize(x,group,file):
    x.to_csv(out/(file+'_seed.csv'),index=False)
    z=x.groupby(group)
    assert (z.size()==4).all()
    s=z[['trainable','raw','unit','balanced','raw_dual','unit_dual','raw_upper','unit_upper']].agg(['mean','std'])
    s.columns=['_'.join(i) for i in s.columns]
    s.to_csv(out/(file+'_summary.csv'))
rows=[]
detail=[]
for (batch,method,strategy),x in data[data.k<=32].groupby(['batch','method','strategy']):
    cost={g:3840 if 'ffn' in g else 1536 for g in x.group.unique()}
    w=x.mass/x.groupby(['seed','basis','k']).mass.transform('sum')
    z=x[['seed','group','k','basis']].copy()
    for key in ('dual_energy','fixed_layer16','upper_bound'):
        z[key]=w*x[key]
    p=z.pivot(index=['seed','group','k'],columns='basis',values=['dual_energy','fixed_layer16','upper_bound'])
    p.columns=[k+{'dual_energy':'_dual','fixed_layer16':'','upper_bound':'_upper'}[v] for v,k in p.columns]
    p['balanced']=(p.raw+p.unit)/2
    for seed in [7,42,3407,2025]:
        train=p.drop(index=seed,level='seed').groupby(['group','k']).mean()
        test=p.xs(seed)
        for objective,grid in [('raw',(8,12,16,24,32)),('unit',(8,12,16,24,32)),('balanced',(8,12,16,24,32)),('raw_dual',(8,12,16,24,32)),('expanded',tuple(range(4,33,4)))]:
            params,schedule=select(train[objective if objective!="expanded" else "balanced"].to_dict(),cost,grid)
            selected=test.loc[list(schedule.items())]
            assert len(selected)==len(cost) and params<=cap
            meta=dict(batch=batch,method=method,strategy=strategy,seed=seed,criterion=objective,trainable=params)
            rows.append(dict(**meta,**selected.sum().to_dict()))
            for g,k in schedule.items():
                detail.append(dict(**meta,group=g,k=k,basis_cost=k*cost[g]))
pd.DataFrame(detail).to_csv(out/'selected_widths.csv',index=False)
summarize(pd.DataFrame(rows),['batch','method','strategy','criterion'],'selection')
print('Verified budget and LOO choices for',len(rows),'held-out scores')
# Same parameter counts and same attention policy for both strategies.
rows=[]
measures=['dual_energy','fixed_layer16','upper_bound']
for key,group in data[data.strategy.isin(['separate','ffn_cross'])].groupby(['batch','method','seed','basis','strategy']):
    meta=dict(zip(['batch','method','seed','basis','strategy'],key))
    sep=key[-1]=='separate'
    for design in ['small','matched','large']:
        z=[]
        price=base
        for name,s in group.groupby('group'):
            ffn='ffn' in name
            if not ffn:
                k=12
            elif design=='small':
                k=8 if sep else 16
            elif design=='large':
                k=12 if sep else 24
            elif sep:
                k=8 if name=='decoder__ffn__wo' else 12
            else:
                k=20 if name=='ffn__wo' else 24
            z.append(s[s.k==k].iloc[0])
            price+=k*(3840 if ffn else 1536)
        z=pd.DataFrame(z)
        assert price==dict(small=379200,matched=425280,large=440640)[design]
        for subset,fr in [('all',z),('ffn',z[z.group.str.contains('ffn')])]:
            row=(fr[measures].mul(fr.mass,axis=0).sum()/fr.mass.sum()).to_dict()
            rows.append(dict(**meta,subset=subset,design=design,params=price,**row))
df=pd.DataFrame(rows)
df.to_csv(out/'equal_cost_seed.csv',index=False)
ix=['batch','method','basis','design','subset','params']
t=df.pivot(index=ix+['seed'],columns='strategy',values=measures)
t.columns=[b+'_'+a for a,b in t.columns]
for v in measures:
    t['diff_'+v]=t['separate_'+v]-t['ffn_cross_'+v]
    t['wins_'+v]=(t['diff_'+v]>1e-10).astype(int)
q=t.reset_index().groupby(ix)[list(t.columns)].agg(['mean','std'])
q.columns=['_'.join(k) for k in q.columns]
q.to_csv(out/'equal_cost_summary.csv')
