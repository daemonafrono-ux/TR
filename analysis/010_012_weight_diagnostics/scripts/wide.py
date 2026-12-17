"""Complete 4--64 two-sided curves and quantify the layer unfolding constraint for all policies.
Inputs are the seed-local groups and the original frozen LoRA checkpoints. No model is run.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from capacity import D,OUT,SEEDS,params,loras,gram
import numpy as np
import pandas as pd
import scipy.linalg as la
ks=[4,8,9,12,16,20,24,28,32,48,64]
def probe(fs,basis):
    H=gram(fs)
    den=np.ones(len(fs)) if basis=='raw' else np.sqrt(H.diagonal())
    mass=(H.diagonal()/den**2).sum()
    e=la.eigvalsh(H/np.outer(den,den))[::-1]
    el=min(e[:16].sum()/mass,1.)
    U,si,_=la.svd(np.hstack([u*(s/n) for (u,s,v),n in zip(fs,den)]),full_matrices=False)
    V,so,_=la.svd(np.hstack([v*(s/n) for (u,s,v),n in zip(fs,den)]),full_matrices=False)
    W=np.stack([((U[:,:64].T@u)*(s/n))@(v.T@V[:,:64]) for (u,s,v),n in zip(fs,den)])
    ans=[]
    for k in ks:
        core=W[:,:k,:k].reshape(len(fs),-1)
        sv=la.svdvals(core)
        q=np.sum(sv**2)/mass
        three=np.sum(sv[:16]**2)/mass
        bound=min(el,np.sum(si[:k]**2)/mass,np.sum(so[:k]**2)/mass)
        assert three<=bound+1e-9
        if abs(q-1)<1e-12: q=1.
        per=np.sum(core**2,axis=1)*den**2/H.diagonal()
        ans.append((dict(k=k,mass=mass,dual_energy=q,fixed_layer16=three,layer16=el,upper_bound=bound),per))
    return ans
def execute():
    rows=[]
    details=[]
    for batch in ('010','012'):
        folder=D/'results'/batch
        idx=pd.read_csv(folder/'tr_weights'/'checkpoints.csv')
        for method,rel in [('LoRA16','joint'),('LoRA1','joint_lora1')]:
            for seed in SEEDS:
                prefix=folder/rel/f'seed{seed}'
                g=pd.read_csv(prefix/'membership.csv')
                row,=idx[(idx.method==method)&(idx.seed==seed)].itertuples()
                p=params(row)
                ids=sorted(g.module.unique())
                assert len(ids)==192
                factors=dict(zip(ids,loras({'members':[{'module':i} for i in ids]},p,row.scale)))
                memo={}
                for (strategy,group),members in g.groupby(['strategy','group']):
                    sites=tuple(members.sort_values('index').module)
                    for basis in ('raw','unit'):
                        key=(sites,basis)
                        if key not in memo:
                            memo[key]=probe([factors[m] for m in sites],basis)
                        info=dict(batch=batch,method=method,seed=seed,strategy=strategy,group=group,basis=basis)
                        for result,per in memo[key]:
                            rows.append(dict(**info,**result))
                            if result["k"] in (20,28,48,64):
                                for name,val in zip(sites,per):
                                    details.append(dict(**info,k=result['k'],site=name,energy=min(1.,val)))
                print('Completed',batch,method,seed,flush=True)
    return pd.DataFrame(rows),pd.DataFrame(details)
def summarize(x,y):
    key=['batch','method','strategy','basis','k']
    for b in ('010','012'):
        for m,rel in [('LoRA16','joint'),('LoRA1','joint_lora1')]:
            ref=pd.read_csv(D/'results'/b/rel/'reconstruction_by_seed.csv').query('method=="both" and k<=32')
            comp=x[(x.batch==b)&(x.method==m)&(x.k.isin([4,8,9,12,16,24,32]))].merge(ref,on=['strategy','basis','group','k','seed'],validate='1:1')
            diff=np.max(np.abs(comp.energy-comp.dual_energy))
            assert len(comp)==46*4*2*7 and diff<1e-10
            print('Independent replication through k=32',b,m,len(comp),'max error',diff)
    y.to_csv(OUT/'wide_positions.csv',index=False)
    x.to_csv(OUT/'wide_groups.csv',index=False)
    t=x.copy()
    cols=['dual_energy','fixed_layer16','layer16','upper_bound']
    t[cols]=t[cols].mul(t.mass/t.groupby(key+['seed']).mass.transform('sum'),axis=0)
    s=t.groupby(key+['seed'])[cols].sum().reset_index()
    s['dual_error']=np.sqrt((1-s.dual_energy).clip(lower=0).where(s.dual_energy<1-1e-12,0))
    s.to_csv(OUT/'wide_seed.csv',index=False)
    zz=s.groupby(key)[cols+['dual_error']].agg(['mean','std'])
    zz.columns=['_'.join(i) for i in zz.columns]
    zz.to_csv(OUT/'wide_summary.csv')
if __name__=='__main__':
    summarize(*execute())
