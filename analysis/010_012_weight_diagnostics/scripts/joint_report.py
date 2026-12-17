"""Combine per-seed diagnostics, audit exact checks, and compare budget-matched width assignments."""
from pathlib import Path
import json, math, os
for env in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(7,42,3407,2025)
APPROACHES=['separate','ffn_cross','self_attn_cross','attn_cross']
WIDTH=[4,8,9,12,16,24,32]
FIXED={'ts_projection':22272,'.g_layer':3072,'.delta_layers.':9216,'.gate_logits.':576}
BASE=sum(FIXED.values())
CAP=427776
EPS=1e-12


def read(p):
    return json.loads(p.read_text())


def write(obj,p):
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def tab(d,key):
    return pd.concat([pd.read_csv(d/f'seed{s}'/f'{key}.csv',dtype={'batch':str}) for s in SEEDS],ignore_index=True)


def key_summary(frame,keys,columns=None):
    if columns is None:
        columns=[c for c in frame.select_dtypes(include='number').columns if c not in set(keys+['seed'])]
    assert not frame.duplicated(keys+['seed']).any(), keys
    g=frame.groupby(keys,sort=False,dropna=False)
    counts=g.seed.nunique().rename('seeds')
    return pd.concat([counts,g[columns].mean().add_suffix('_mean'),g[columns].std(ddof=1).add_suffix('_sd')],axis=1).reset_index()


def stats(frame,keys,cols,d,stem,keep=True):
    if keep:
        frame.to_csv(d/f'{stem}_by_seed.csv',index=False)
    result=key_summary(frame,keys,cols)
    result.to_csv(d/f'{stem}_summary.csv',index=False)
    return result


def pair_changes(frame,keys,value,left,right,col,metric,smaller=True):
    a=frame[frame[col]==left][['seed',*keys,value]].copy().rename(columns={value:'initial'})
    b=frame[frame[col]==right][['seed',*keys,value]].copy().rename(columns={value:'alternative'})
    p=a.merge(b,on=['seed',*keys],validate='one_to_one')
    assert len(p)==len(a)==len(b)
    p['metric']=metric
    p['initial_name']=left
    p['alternative_name']=right
    p['delta']=p.alternative-p.initial
    p['wins']=((p.delta if smaller else -p.delta)<-1e-12).astype(int)
    return p


def pair_stats(frame,keys,d,name):
    frame.to_csv(d/f'{name}_by_seed.csv',index=False)
    p=key_summary(frame,keys,['initial','alternative','delta'])
    wins=frame.groupby(keys,sort=False,dropna=False).wins.sum().rename('alternative_wins').reset_index()
    p=p.merge(wins,on=keys,validate='one_to_one')
    p.to_csv(d/f'{name}_summary.csv',index=False)


def mode_spectra(pairs,membership,sites):
    """Any layer-wise vec(ΔW) lives in a <=16 coefficient span when the outside TR ranks are 4 and 4."""
    norms=sites.set_index(['seed','module']).frobenius
    pairs={idx:g for idx,g in pairs.groupby(['seed','strategy','group'])}
    rows=[]
    for idx,df in membership.groupby(['seed','strategy','group']):
        seed,strategy,name=idx
        n=len(df)
        z=pairs[idx]
        ij=(z.index_i.to_numpy()-1,z.index_j.to_numpy()-1)
        c=np.eye(n)
        c[ij]=z.full_cosine.fillna(0).to_numpy()
        c[ij[::-1]]=c[ij]
        scale=np.array([norms[seed,k] for k in df.sort_values('index').module])
        for basis,m in [('raw',scale),('unit',(scale>EPS).astype(float))]:
            gram=c*m[None,:]*m[:,None]
            eig=np.linalg.eigvalsh(gram)[::-1]
            assert eig.min()>=-1e-10*eig.max()
            eig=eig.clip(min=0)
            cum=eig.cumsum()/eig.sum()
            stat={f'E{k}':min(1,cum[min(k,n)-1]) for k in [1,2,4,8,9,12,16,24,32]}
            rows.append(dict(seed=seed,strategy=strategy,group=name,basis=basis,layers=n,**stat,
                             R95=int(np.searchsorted(cum,.95)+1),R99=int(np.searchsorted(cum,.99)+1),
                             layer_lower_bound=math.sqrt(max(0,1-stat['E16'])) if n>16 else 0.0))
    return pd.DataFrame(rows)


def allocate(cost,energy,choices):
    # Exact multiple-choice knapsack over integer parameter costs.
    opts={0:(0.0,())}
    for g in sorted(cost):
        new={}
        for prev,(loss,sel) in opts.items():
            for s in choices:
                budget=prev+cost[g]*s
                if BASE+budget>CAP:
                    continue
                cand=(loss+energy[g,s],(*sel,s))
                if budget not in new or cand<new[budget]:
                    new[budget]=cand
        opts=new
    best=min(opts,key=lambda b:(opts[b][0],b))
    return dict(zip(sorted(cost),opts[best][1]))


def costs_and_fits(rec,folder):
    # alpha is the mass carried by the group in one seed. Each seed has equal total mass.
    rows=[]
    configs=[]
    for (strategy,basis),data in rec[rec.method=='both'].groupby(['strategy','basis']):
        cost={r.group:int(4*(r.d_in+r.d_out)) for r in data.itertuples()}
        assert len(cost) in (6,10,14,16)
        if strategy=='ffn_cross':
            assert BASE+sum(cost.values())*4==452928
        errors={}
        scales={}
        for seed,frame in data.groupby('seed'):
            w=frame[frame.k==16].set_index('group')['sum_energy' if basis=='raw' else 'n_layers']
            w=w/w.sum()
            for r in frame[frame.k%4==0].itertuples():
                key=(seed,r.group,int(r.k//4))
                errors[key]=w[r.group]*r.error**2
                scales[key]=w[r.group]
        for holdout in SEEDS:
            train=[s for s in SEEDS if s!=holdout]
            avg={(g,h):np.mean([errors[s,g,h] for s in train]) for g in cost for h in (2,3,4,6,8)}
            options={'uniform_s4':dict.fromkeys(cost,4),'uniform_s3':dict.fromkeys(cost,3),
                     'fixed_attn4_ffn3':{g:(3 if 'ffn' in g else 4) for g in cost},
                     'fixed_attn3_ffn2':{g:(2 if 'ffn' in g else 3) for g in cost},
                     'fixed_attn3_ffn4':{g:(4 if 'ffn' in g else 3) for g in cost},
                     'fixed_attn2_ffn6':{g:(6 if 'ffn' in g else 2) for g in cost},
                     'fixed_2dec4other':{g:(2 if 'decoder__self_attn' in g else 4) for g in cost},
                     'fixed_decoder5':{g:(3 if ('decoder__self_attn' in g or g=='decoder__cross_attn__v') else 4) for g in cost},
                     'cv_234':allocate(cost,avg,(2,3,4)),
                     'cv_23468':allocate(cost,avg,(2,3,4,6,8))}
            for label,option in options.items():
                total=BASE+sum(cost[g]*s for g,s in option.items())
                if label.startswith('cv_'):
                    assert total<=CAP
                train_err2=sum(avg[g,h] for g,h in option.items())
                held_err2=sum(errors[holdout,g,h] for g,h in option.items())
                rows.append(dict(seed=holdout,strategy=strategy,basis=basis,proposal=label,
                                 train_mse=train_err2,proxy_error=math.sqrt(held_err2),
                                 params=total,within_cap=int(total<=CAP)))
                for g,h in option.items():
                    configs.append(dict(seed=holdout,strategy=strategy,basis=basis,proposal=label,
                                        group=g,s=h,basis_width=4*h,cost=cost[g]*h,group_weight=scales[holdout,g,h],
                                        weighted_error2=errors[holdout,g,h]))
    folds=pd.DataFrame(rows)
    details=pd.DataFrame(configs)
    stats(folds,['strategy','basis','proposal'],None,folder,'budget')
    stats(details,['strategy','basis','proposal','group'],None,folder,'budget_choices')
    x=folds[folds.strategy=='ffn_cross']
    diffs=[pair_changes(x,['basis'],'proxy_error','uniform_s4',p,'proposal','proxy_error')
           for p in x.proposal.unique() if p!='uniform_s4']
    pair_stats(pd.concat(diffs),['initial_name','alternative_name','metric','basis'],folder,'budget_contrasts')
    return folds


def aggregate(batch,rank):
    d=ROOT/'results'/batch/('joint' if rank==16 else 'joint_lora1')
    checks=[read(d/f'seed{s}/audit.json') for s in SEEDS]
    for c in checks:
        assert c['rank']==rank
        pp=read(Path(c['tr4_grouping']['directory'])/'parameters.json')
        counts=pp['trainable_tensors']
        for key,size in FIXED.items():
            assert sum(v['count'] for n,v in counts.items() if key in n)==size
        assert pp['trainable']==452928
    j=tab(d,'joint')
    rec=tab(d,'reconstruction')
    pol=tab(d,'policies')
    pairs=tab(d,'pairs')
    sim=tab(d,'similarity')
    mem=tab(d,'membership')
    sites=tab(d,'sites')
    assert len(j)==4*46*4 and len(sites)==4*192
    gkeys=['strategy','group','layers','basis']
    stats(j,[*gkeys,'side'],None,d,'joint')
    stats(rec,[*gkeys,'method','k'],None,d,'reconstruction')
    stats(pol,['strategy','basis','subset','method','k'],None,d,'policies')
    stats(sim,['strategy','group','layers','relation'],None,d,'similarity')
    stats(pairs,['strategy','group','layers','index_i','index_j','site_i','site_j','relation'],
          ['input_abs','output_abs','rank1_abs','rank1_signed','full_cosine','close_pair']+[c for c in pairs if c.startswith(('in_sub','out_sub'))],
          d,'pairs',keep=False)
    # Per-matrix energy-weighted and equally weighted means under each TR partition.
    join=mem.merge(sites,on=['seed','module','projection','depth','d_in','d_out'],validate='many_to_one')
    site_agg=[]
    for (seed,strategy,name),g in join.groupby(['seed','strategy','group']):
        m=g.frobenius.values**2
        keys=[k for k in ['E1','E2','E4','E8','E9','E16','R90','R95','R99'] if k in g]
        site_agg.append(dict(seed=seed,strategy=strategy,group=name,
                             **{f'equal_{k}':g[k].mean() for k in keys},
                             **{f'weighted_{k}':np.average(g[k],weights=m) for k in keys}))
    stats(pd.DataFrame(site_agg),['strategy','group'],None,d,'site_energies')
    modes=mode_spectra(pairs,mem,sites)
    stats(modes,gkeys,None,d,'layer_mode')
    changes=[]
    for metric in ('E4','E8','E9','E12','E16','E32'):
        changes.append(pair_changes(j,['strategy','group','layers','side'],metric,'raw','unit','basis',metric,False))
    pair_stats(pd.concat(changes),['initial_name','alternative_name','strategy','group','layers','side','metric'],d,'normalization_contrasts')
    changes=[]
    targets=[('separate','ffn_cross','ffn'),('ffn_cross','self_attn_cross','self_attention'),
             ('self_attn_cross','attn_cross','attention')]
    paired=pol[pol.method=='both'].copy()
    for prev,alt,subset in targets:
        q=paired[paired.subset.isin([subset,'all'])].copy()
        changes.append(pair_changes(q,['basis','subset','k'],'error',prev,alt,'strategy','same_width'))
        # Compare widths with equal sum of input/output dimensions times basis widths.
        for k in (4,8,12,16):
            zz=paired[(paired.subset==subset)&(((paired.strategy==prev)&(paired.k==k))|((paired.strategy==alt)&(paired.k==2*k)))].copy()
            zz.loc[:,'k']=k
            changes.append(pair_changes(zz,['basis','subset','k'],'error',prev,alt,'strategy','matched_budget'))
    pair_stats(pd.concat(changes),['initial_name','alternative_name','basis','subset','metric','k'],d,'merge_contrasts')
    costs_and_fits(rec,d)
    per=pol[(pol.strategy=='ffn_cross')&(pol.subset=='all')]
    p_summary=key_summary(per,['basis','method','k'],['error','lower_bound','energy','input_energy','output_energy'])
    code={key:max(q['numerical'][key] for q in checks) for key in checks[0]['numerical']}
    output=dict(batch=batch,rank=rank,seeds=list(SEEDS),n_sites=len(sites),n_groups_by_strategy=checks[0]['group_counts'],
                zero_total=int(sites.zero.sum()),near_ties=int(sites.close_top2.sum()),near_zero_single_sv=int(sites.near_zero_sv.sum()),
                near_zero_joint_sv_including_repeated_groups=int(j.near_zero_sv.sum()),checks_max=code,
                total_subspaces=len(j),total_pair_records=len(pairs),
                shared_error=json.loads(p_summary.to_json(orient='records',double_precision=12)),
                fixed_parameters=FIXED,cap=CAP)
    write(output,d/'overview.json')
    print('Verified and summarized',batch,rank,'near-ties',output['near_ties'],'max errors',code,flush=True)


if __name__=='__main__':
    for batch in ('010','012'):
        for rank in (1,16):
            aggregate(batch,rank)
        root=ROOT/'results'/batch
        parts=[]
        for rank,name in [(1,'joint_lora1'),(16,'joint')]:
            df=pd.read_csv(root/name/'policies_by_seed.csv')
            parts.append(df[df.method=='both'])
        keys=['strategy','basis','subset','k']
        delta=pair_changes(pd.concat(parts),keys,'error',1,16,'rank','error')
        pair_stats(delta,['initial_name','alternative_name','metric',*keys],root/'joint','lora16_minus_lora1')
