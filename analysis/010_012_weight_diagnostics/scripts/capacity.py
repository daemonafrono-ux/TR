"""Phase 1. Compare the three mode ranks, current TR utilization and local residuals.
Read only archived tensors. All linear algebra is CPU float64 on compact factors.
"""
import os
for v in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[v]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import scipy.linalg as la
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
D=Path(__file__).resolve().parents[1]
OUT=D/'results'/'capacity'
OUT.mkdir(exist_ok=True)
K=(1,2,4,8,9,12,16,20,24,32,48,64)
CAND=((4,5),(4,6),(4,4),(4,3),(4,2),(3,3),(2,2))
SEEDS=(7,42,3407,2025)
EPS=1e-12
def read(p):
    return json.loads(p.read_text())
def params(row):
    f=Path(row.checkpoint)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256
    ck=torch.load(f,map_location='cpu',weights_only=True)
    assert (ck['epoch'],ck['step'])==(row.epoch,row.step)
    return {k:v.detach().double().numpy() for k,v in ck['parameters'].items()}
def qr(x):
    return la.qr(x,mode='economic')
def loras(g,p,scale):
    factors=[]
    for m in g['members']:
        stem='backbone.base_model.model.'+m['module']+'.lora_'
        q,R=qr(p[stem+'A.default.weight'].T)
        h,T=qr(p[stem+'B.default.weight'])
        u,s,v=la.svd(scale*R@T.T,full_matrices=False)
        factors.append((q@u,s,h@v.T))
    return factors
def tr(g,p,tasks,scale):
    stem='backbone.tr_groups.'+g['name']+'.'
    _,R=qr(p[stem+'g_in'].transpose(1,0,2).reshape(g['in_features'],16))
    _,T=qr(p[stem+'g_out'].transpose(2,0,1).reshape(16,g['out_features']).T)
    for task in tasks:
        a=p[stem+'g_layer']
        b=p[stem+'layer_router.delta_layers.'+task]
        gate=1/(1+np.exp(-p[stem+'layer_router.gate_logits.'+task]))
        # All slices have the same two outer orthonormal factors, which cancel.
        yield task,np.stack([scale*R@np.kron(x.T,np.eye(4))@T.T for x in (a+gate[None,:,None]*b).transpose(1,0,2)])
def metrics(eigen):
    e=np.maximum(eigen,0.)
    assert e[0]>EPS and e[-1]>=0
    cum=np.clip(np.cumsum(e)/e.sum(),0,1)
    cum[-1]=1.
    return {**{f'R{k}':np.searchsorted(cum,k/100)+1 for k in (90,95,99)},
            **{f'E{k}':cum[min(k,len(e))-1] for k in K}}
def norm2(x):
    return np.sum(x*x)
def gram(factors):
    # Exact signed Frobenius inner products, via small cross-Grams only.
    H=np.zeros((len(factors),)*2)
    for i,(u,s,v) in enumerate(factors):
        for j,(w,z,y) in enumerate(factors[:i+1]):
            H[i,j]=H[j,i]=np.sum((u.T@w)*(v.T@y)*s[:,None]*z[None,:])
    return H
def residual(u,s,v,P,Q,x):
    # Rank-one energy of Delta - P x Q^T via QR of its factor concatenations.
    A=qr(np.column_stack([u,P]))[1]
    B=qr(np.column_stack([v,Q]))[1]
    R=(A[:,:len(s)]*s)@B[:,:len(s)].T-A[:,len(s):]@x@B[:,len(s):].T
    assert np.isclose(norm2(R),norm2(s)-norm2(x),atol=1e-9*max(1,norm2(s)))
    return la.svdvals(R)[0]**2
def lora_caps(meta,factors):
    H=gram(factors)
    assert np.all(H.diagonal()>EPS)
    for basis in ('raw','unit'):
        d=np.sqrt(H.diagonal()) if basis=='unit' else np.ones(len(H))
        M=H/np.outer(d,d)
        mass=np.trace(M)
        lam=la.eigvalsh(M)[::-1]
        assert lam[-1]>-1e-10*lam[0]
        U,si,_=la.svd(np.hstack([u*(s/n) for (u,s,v),n in zip(factors,d)]),full_matrices=False)
        V,so,_=la.svd(np.hstack([v*(s/n) for (u,s,v),n in zip(factors,d)]),full_matrices=False)
        spec=[si**2,so**2,lam]
        a,b,c=map(metrics,spec)
        for side,e in zip(('input','output','layer'),spec):
            assert np.isclose(e.sum(),mass)
            modes.append(dict(**meta,task='all',basis=basis,side=side,mass=mass,**metrics(e)))
        for r,m in CAND:
            k=r*m
            P,Q=U[:,:k],V[:,:k]
            # Limit only the dimension of the layer mode after projecting both sides.
            X=np.stack([(P.T@u*(s/n))@(v.T@Q) for (u,s,v),n in zip(factors,d)])
            sv=la.svdvals(X.reshape(len(X),-1))
            two=norm2(sv)/mass
            three=norm2(sv[:r*r])/mass
            ei,eo,el=a[f'E{k}'],b[f'E{k}'],c[f'E{r*r}']
            bound=min(ei,eo,el)
            assert three<=bound+1e-9 and three<=two+1e-9
            gain=sum(residual(u,s/n,v,P,Q,x) for (u,s,v),n,x in zip(factors,d,X))/mass
            assert two+gain<=1+1e-9
            caps.append(dict(**meta,basis=basis,candidate=f'{r}-{r}-{m}',k=k,layer_cap=r*r,mass=mass,
                    in_energy=ei,out_energy=eo,layer_energy=el,upper_bound=bound,dual_energy=two,
                    fixed_three=three,local1_gain=gain,dual_plus_local1=two+gain))
def tr_caps(meta,arrays):
    for task,W in arrays.items():
        for basis in ('raw','unit'):
            x=W if basis=='raw' else W/np.linalg.norm(W,axis=(1,2),keepdims=True)
            metrics_by_side={}
            for side,A in [('input',x.transpose(1,0,2)),('output',x.transpose(2,0,1)),('layer',x)]:
                u,sv,_=la.svd(A.reshape(len(A),-1),full_matrices=False)
                e=sv**2
                assert e[16:].sum()<=1e-19*e.sum()
                metrics_by_side[side]=(u,metrics(e))
                modes.append(dict(**meta,task=task,basis=basis,side=side,mass=e.sum(),**metrics(e)))
            if task!='pooled':
                continue
            P,a=metrics_by_side['input']
            Q,b=metrics_by_side['output']
            _,c=metrics_by_side['layer']
            for r,m in CAND:
                k=r*m
                if k>16:
                    continue
                X=P[:,:k].T@x@Q[:,:k]
                sv=la.svdvals(X.reshape(len(X),-1))
                two=norm2(sv)/norm2(x)
                three=norm2(sv[:r*r])/norm2(x)
                ei,eo,el=a[f'E{k}'],b[f'E{k}'],c[f'E{r*r}']
                bound=min(ei,eo,el)
                assert three<=bound+1e-9 and three<=two+1e-9
                if k==16:
                    assert abs(two-1)<1e-12 and abs(three-1)<1e-12
                    two=three=bound=1.
                caps.append(dict(**meta,basis=basis,candidate=f'{r}-{r}-{m}',k=k,layer_cap=r*r,mass=norm2(x),
                    in_energy=ei,out_energy=eo,layer_energy=el,upper_bound=bound,dual_energy=two,
                    fixed_three=three,local1_gain=np.nan,dual_plus_local1=np.nan))
def process(batch):
    source=D/'results'/batch/'tr_weights'
    archive=pd.read_csv(source/'checkpoints.csv')
    local=pd.read_csv(source/'spectra.csv')
    for seed in SEEDS:
        frame=archive[archive.seed==seed].set_index('method')
        base=Path(frame.loc['TR4'].checkpoint).parents[1]
        groups=read(base/'adapter_groups.json')['groups']
        tasks=read(base/'config.json')['tasks']
        assert len(groups)==14 and sum(g['layers'] for g in groups)==192
        assert sum(g['in_features']+g['out_features'] for g in groups)==26112
        for method,row in frame.iterrows():
            p=params(row)
            assert p['ts_projection.weight'].size+p['ts_projection.bias'].size==22272
            assert sum(x.size for x in p.values())==row.trainable
            for g in groups:
                meta=dict(batch=batch,seed=seed,method=method,group=g['name'],layers=g['layers'],
                          module='ffn' if g['name'].startswith('ffn') else 'attn')
                f=local[(local.seed==seed)&(local.method==method)&(local.group==g['name'])]
                if method=='TR4':
                    arr=dict(tr(g,p,tasks,row.scale))
                    for t,A in arr.items():
                        assert np.allclose(f[f.task==t].sort_values('layer').fro,np.linalg.norm(A,axis=(1,2)),rtol=1e-10)
                    tr_caps(meta,dict(arr,pooled=np.concatenate(list(arr.values()))))
                else:
                    factors=loras(g,p,row.scale)
                    assert np.allclose(f.sort_values('layer').fro,[la.norm(s) for _,s,_ in factors],rtol=1e-10)
                    lora_caps(meta,factors)
        print('Reconstructed all factors and checked norms',batch,seed,flush=True)
def stats(df,keys,cols,name):
    t=df.groupby(keys)[cols].agg(['mean','std'])
    assert df.groupby(keys).size().eq(4).all()
    t.columns=['_'.join(c) for c in t]
    t.to_csv(OUT/(name+'.csv'))
    return t.reset_index()
def aggregate():
    cm=pd.DataFrame(caps)
    mo=pd.DataFrame(modes)
    mo.to_csv(OUT/'mode_seed.csv',index=False)
    cm.to_csv(OUT/'group_seed.csv',index=False)
    stats(mo,['batch','method','task','group','basis','side'],['mass','R90','R95','R99']+[f'E{k}' for k in K],'mode_summary')
    grouping=['batch','method','basis','candidate','k','layer_cap']
    metrics=list(cm.columns[cm.columns.get_loc('mass')+1:])
    stats(cm,grouping+['group'],['mass']+metrics,'group_summary')
    data=[]
    for key,z in cm.groupby(grouping+['seed']):
        for subset,s in [('all',z),('attn',z[z.module=='attn']),('ffn',z[z.module=='ffn'])]:
            w=s.mass/s.mass.sum()
            row=dict(zip(grouping+['seed'],key))
            r={col:(s[col]*w).sum(min_count=1) for col in metrics}
            r.update(dual_error=np.sqrt(max(0,1-r['dual_energy'])),error_floor=np.sqrt(max(0,1-r['upper_bound'])))
            data.append(dict(**row,subset=subset,**r))
    ps=pd.DataFrame(data)
    ps['trainable']=[22272+26112*k+192*(4*l+3) for k,l in zip(ps.k,ps.layer_cap)]
    ps.to_csv(OUT/'candidate_seed.csv',index=False)
    stats(ps,grouping+['trainable','subset'],metrics+['dual_error','error_floor'],'candidate_summary')
    # Counterfactual positional residuals placed on top of the same two-sided projections.
    tests=[]
    for key,z in cm[cm.method!='TR4'].groupby(['batch','method','basis','seed']):
        for design in ('443_encQK4_ffn5','442_encQK4_ffn6','442_ffn1_fixedgate','444','443_attn_444_ffn','442_ffn1','443_selfQK1','442_encQ1_ffn1','443_444wi_444wo_442dsQK'):
            costs=22272-576*int(design.endswith("fixedgate"))
            en=mass=limit=third=0.
            for group,d in z.groupby('group'):
                ffn=group.startswith('ffn')
                encq=group=='encoder__self_attn__q'
                dsqk=group in ('decoder__self_attn__q','decoder__self_attn__k')
                encqk=group in ('encoder__self_attn__q','encoder__self_attn__k')
                m,local={'443_encQK4_ffn5':(5 if ffn else 4 if encqk else 3,False),
                    '442_encQK4_ffn6':(6 if ffn else 4 if encqk else 2,False),
                    '442_ffn1_fixedgate':(2,ffn),'444':(4,False),'443_attn_444_ffn':(4 if ffn else 3,False),
                    '442_ffn1':(2,ffn),'443_selfQK1':(3,('__self_attn__' in group and group[-1] in 'qk')),
                    '442_encQ1_ffn1':(2,ffn or encq),'443_444wi_444wo_442dsQK':(4 if ffn else 2 if dsqk else 3,False)}[design]
                row=d[d.k==4*m].iloc[0]
                io=3840 if ffn else 1536
                costs+=4*m*io+row.layers*(67+local*io)
                en+=row.mass*(row.dual_energy+local*row.local1_gain)
                if not local:
                    limit+=row.mass*row.upper_bound
                    third+=row.mass*row.fixed_three
                mass+=row.mass
            tests.append(dict(zip(['batch','method','basis','seed'],key),design=design,trainable=costs,energy=en/mass,upper_bound=limit/mass if '1' not in design else np.nan,fixed_three=third/mass if '1' not in design else np.nan))
    test=pd.DataFrame(tests)
    test.to_csv(OUT/'design_seed.csv',index=False)
    stats(test,['batch','method','basis','design','trainable'],['energy','upper_bound','fixed_three'],'design_summary')
if __name__=='__main__':
    modes,caps=[],[]
    for batch in ['010','012']:
        process(batch)
    aggregate()
