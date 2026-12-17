#!/usr/bin/env python3
"""Generate the weight summaries from tr_weights.py. No model loading."""
from __future__ import annotations
import json
import os
from pathlib import Path

D=Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",MPLBACKEND="Agg")
import numpy as np
import pandas as pd

FIG=D/"figures"/"tr_weights"
SEEDS=[7,42,3407,2025]
BATCHES=["010","012"]
RANKS=["e1","e2","e4","e8","e9","e12","e16","r90","r95","r99","stable_rank","effective_rank",
       "num_rank","fro","sigma_min","sigma_max","zero"]
TASKS={k:["cwru-v2","cmapss-v2",v] for k,v in zip(BATCHES,["psm-old","tep"])}
MODULES=["encoder__self_attn","encoder__ffn","decoder__self_attn","decoder__cross_attn","decoder__ffn"]
LABELS={"cwru-v2":"CWRU","cmapss-v2":"C-MAPSS","psm-old":"PSM","tep":"TEP",
        **dict(zip(MODULES,["Enc self","Enc FFN","Dec self","Dec cross","Dec FFN"]))}
GROUPS=[m+"__"+p for m in [MODULES[0],MODULES[2],MODULES[3]] for p in "qkvo"]+["ffn__wi","ffn__wo"]
for g in GROUPS:
    name,p=g.rsplit('__',1)
    LABELS[g]=LABELS.get(name,'FFN')+' '+(p.upper() if len(p)==1 else p)
COLORS=["#2563A6","#D97706","#008579","#8053AD","#BE4554"]
TINY=1e-12
SPACES=["weight","weight_private","core","core_private"]
LEVELS=["all","family","stack","module","kind","group","projection","depth","depth_bin","stack_depth","site"]
KS=[1,2,4,8,9,12,16]


def out(batch):
    return D/"results"/batch/"tr_weights"


def load(batch,table):
    return pd.read_csv(out(batch)/(table+".csv"),dtype={'batch':str,'stratum':str},float_precision='round_trip')


def write(df,path):
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False,float_format='%.14g')
    tmp.replace(path)


def save_json(value,path):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(path)


def by_seed(t,cols):
    keys=[c for c in cols if c!="seed"]
    assert not t.duplicated(cols).any()
    grouped=t.groupby(keys,sort=False,dropna=False)
    n=grouped["seed"].nunique()
    assert n.min()==n.max()==4
    metrics=[c for c in t if c not in cols and pd.api.types.is_numeric_dtype(t[c])]
    agg=grouped[metrics].agg(["mean","std"]).copy()
    agg.columns=[k+"_"+("sd" if stat=="std" else stat) for k,stat in agg.columns]
    agg.insert(0,"n_seeds",n)
    return agg.copy().reset_index()


def avg(df,keys,metrics,wt):
    # Seed-wise means. Exclude undefined site metrics from both numerator and denominator.
    mask=df[metrics].notna()
    bundle=pd.concat([df[keys],df[metrics].mul(wt,axis=0),mask.mul(wt,axis=0).add_suffix('_den')],axis=1)
    grouped=bundle.groupby(keys,sort=False,dropna=False)
    sums=grouped.sum(numeric_only=True)
    denom=sums[[c+'_den' for c in metrics]].copy()
    denom.columns=metrics
    return sums[metrics]/denom.where(denom>TINY**2)


def organize(df,keys,table):
    rank=table in {"spectra","cores","factors"}
    grp=df.groupby(keys,sort=False,dropna=False)
    names={"contribution":"gate","pairs":"core_cos"}
    metrics=RANKS if rank else [c for c in df.columns.tolist()[df.columns.get_loc(names[table]):]
             if pd.api.types.is_numeric_dtype(df[c]) and c not in {"stack_depth","depth","seed"}]
    result=grp[metrics].mean()
    result.insert(0,"n_sites",grp.size())
    if rank:
        result["n_valid"]=grp.e1.count()
        result["total_energy"]=grp.energy.sum()
        result=result.join(avg(df,keys,metrics,df.energy).add_prefix("ew_"))
    elif table=="contribution":
        result["n_valid_cos"]=grp.weight_cos.count()
        for metric in ["gate","weight_private_ratio","weight_cos","core_private_ratio","core_cos","weight_vs_gate05"]:
            for q in [0,.05,.25,.5,.75,.95,1]:
                result[metric+"_p"+str(int(q*100))]=grp[metric].quantile(q)
        for space in ["weight","core"]:
            m=[k for k in metrics if k.startswith(space+'_')]
            if space=='weight':
                m+=['gate']
            wt=df[space+'_effective_norm']**2
            result=result.join(avg(df,keys,m,wt).add_prefix('ew_')).copy()
            squared=df[[space+'_'+k+'_norm' for k in ['shared','private','effective']]]**2
            pool=pd.concat([df[keys],squared],axis=1).groupby(keys,sort=False).sum()
            A,B,C=[pool[space+'_'+k+'_norm'] for k in ["shared","private","effective"]]
            result[space+'_joint_private_ratio']=np.sqrt(B/C.where(C>TINY**2))
            result[space+'_joint_cos']=grp[space+'_dot'].sum()/np.sqrt(A.where(A>TINY**2)*B.where(B>TINY**2))
            result[space+'_joint_cancellation']=(A+B-C)/(A+B).where(A+B>TINY**2)
            for m in ["vs_gate05","vs_average"]:
                delta=space+'_'+m
                vec=pd.concat([df[keys],(wt*df[delta]**2).rename('d')],axis=1).groupby(keys,sort=False).d.sum()
                result[space+'_joint_'+m]=np.sqrt(vec/C.where(C>TINY**2))
    else:
        for space in SPACES:
            # Dot products of vectorized site updates with their original scales.
            l,r=[grp[space+'_'+k+'_sq'].sum() for k in ('left','right')]
            result[space+'_joint_cos']=grp[space+'_dot'].sum()/np.sqrt(l.where(l>TINY**2)*r.where(r>TINY**2))
            wt=(df[space+'_left_sq']+df[space+'_right_sq'])/2
            result=result.join(avg(df,keys,[space+'_cos',space+'_relative_diff'],wt).add_prefix('ew_'))
        result["n_valid_private_cos"]=grp.weight_private_cos.count()
        result["weight_direction_fraction"]=grp.weight_direction_sq.sum()/grp.weight_diff_sq.sum().where(lambda s:s>TINY**2)
        result["weight_diff_fraction"]=grp.weight_diff_share.sum()
        result["weight_energy_fraction"]=grp.weight_energy_share.sum()
    return result.copy().reset_index()


def add_depth(df):
    return df.assign(stack_depth=df["stack"]+"-"+df["depth"].astype(str),
                     family=np.where(df.kind.eq("ffn"),"FFN","Attention"))


def summarize(batch,table):
    df=load(batch,table)
    if table in {"spectra","cores","factors"}:
        tail=[f"s{i:02}" for i in range(10,17) if f"s{i:02}" in df]
        df["e9"]=1-(df[tail]**2).sum(axis=1)/df.energy.where(df.energy>TINY**2)
    idcol={"spectra":["method","task"],"cores":["component","task"],"factors":["factor"],
           "pairs":["pair"],"contribution":["task"]}[table]
    keys=["batch","seed",*idcol,"level","stratum"]
    levels=["all","group","projection"] if table=="factors" else LEVELS
    if "stack_depth" in levels:
        df=add_depth(df)
    if table=="contribution":
        df["weight_private_exceeds_effective"]=df.weight_private_ratio.gt(1).astype(int)
    if table=="pairs":
        df["weight_abs_cos"]=df.weight_cos.abs()
        df["weight_negative_fraction"]=df.weight_cos.lt(0).astype(int)
        a,b=df.weight_left_sq,df.weight_right_sq
        diff=(a+b-2*df.weight_dot).clip(lower=0)
        df["weight_diff_sq"]=diff
        df["weight_direction_sq"]=(diff-(np.sqrt(a)-np.sqrt(b))**2).clip(lower=0)
        df["weight_energy_sum"]=a+b
        groups=df.groupby(["seed","pair"])
        df["weight_diff_share"]=diff/groups.weight_diff_sq.transform("sum").where(lambda s:s>TINY**2)
        df["weight_energy_share"]=(a+b)/groups.weight_energy_sum.transform("sum").where(lambda s:s>TINY**2)
        write(df,out(batch)/'pair_distances.csv')
    frames=[]
    for level in levels:
        local=df.assign(level=level,stratum="all" if level=="all" else df[level].astype(str))
        frames.append(organize(local,keys,table))
    seed=pd.concat(frames,ignore_index=True)
    stats=by_seed(seed,keys)
    write(seed,out(batch)/(table+'_seed.csv'))
    write(stats,out(batch)/(table+'_summary.csv'))


def truncations(batch):
    """Exact local Frobenius residuals, calculated from discarded singular values.

    This is a mathematical diagnostic only. No checkpoint or adapter is truncated.
    """
    df=add_depth(load(batch,"spectra"))
    assert not df.zero.any()
    s2=df[[f"s{i:02}" for i in range(1,17)]].fillna(0).to_numpy()**2
    total=s2.sum(axis=1)
    assert np.allclose(total,df.energy,rtol=1e-12,atol=TINY**2)
    common=["batch","seed","method","task","family","stack","module","kind","group","projection",
            "depth","depth_bin","stack_depth","site","layer","d_in","d_out","bound","fro","energy"]
    frames=[]
    for k in range(1,17):
        tail=s2[:,k:].sum(axis=1)
        frame=df[common].assign(k=k,energy_kept=1-tail/total,abs_error=np.sqrt(tail),
                                rel_error=np.sqrt(tail/total),squared_error=tail)
        if k in KS and k!=9:
            assert np.allclose(frame.energy_kept,df[f"e{k}"],rtol=1e-12)
        frames.append(frame)
    all_ranks=pd.concat(frames,ignore_index=True)
    selected=all_ranks[all_ranks.k.isin(KS)]
    write(selected,out(batch)/'truncation.csv')
    keys=["batch","seed","method","task","k","level","stratum"]
    records=[]
    for level in LEVELS:
        source=all_ranks if level=="all" else selected
        local=source.assign(level=level,stratum="all" if level=="all" else source[level].astype(str))
        group=local.groupby(keys,sort=False)
        t=group.agg(n_sites=('site','size'),energy_kept=('energy_kept','mean'),
                    abs_error=('abs_error','mean'),rel_error=('rel_error','mean'),
                    total_energy=('energy','sum'),squared_error=('squared_error','sum'),
                    max_rel_error=('rel_error','max'))
        t=t.join(avg(local,keys,['energy_kept','abs_error','rel_error'],local.energy).add_prefix('ew_'))
        t['joint_abs_error']=np.sqrt(t.squared_error)
        t['joint_rel_error']=np.sqrt(t.squared_error/t.total_energy.where(lambda s:s>TINY**2))
        assert np.allclose(t.joint_rel_error**2+t.ew_energy_kept,1.,rtol=1e-12)
        records.append(t.reset_index())
    seed=pd.concat(records,ignore_index=True)
    write(seed,out(batch)/'truncation_seed.csv')
    write(by_seed(seed,keys),out(batch)/'truncation_summary.csv')
    print(batch,'local truncation residuals ready',flush=True)


def correlation_tables(batch):
    """Seed-level comparisons, including same-site relationships within each training."""
    def corr(x,y):
        if min(np.std(x),np.std(y))<=TINY:
            return np.nan
        return float(np.corrcoef(x,y)[0,1])
    df=load(batch,"spectra").query('method=="TR4"')
    cores=load(batch,"cores").query('component=="effective"')
    factors=load(batch,"factors")
    work=df.merge(cores[['seed','task','site','effective_rank','r95']],on=['seed','task','site'],validate='one_to_one',
                  suffixes=('','_core'))
    for k in ("input","output"):
        fi=factors.query('factor==@k')[['seed','group','effective_rank','r95']].rename(
            columns={'effective_rank':'effective_rank_'+k,'r95':'r95_'+k})
        work=work.merge(fi,on=['seed','group'],validate='many_to_one')
    cont=load(batch,"contribution")
    work=work.merge(cont[['seed','task','site','gate','weight_private_ratio','raw_core_private_norm','core_private_ratio']],
                    on=['seed','task','site'],validate='one_to_one')
    rec=[]
    for (s,t),z in work.groupby(['seed','task']):
        a=z.groupby('group').effective_rank.mean()
        entry={'batch':batch,'seed':s,'task':t,
              'corr_core_vs_weight_rank_192sites':corr(z.effective_rank_core,z.effective_rank),
              'corr_input_vs_weight_rank_14groups':corr(z.groupby('group').effective_rank_input.mean(),a),
              'corr_output_vs_weight_rank_14groups':corr(z.groupby('group').effective_rank_output.mean(),a),
              'corr_gate_vs_weight_private_ratio':corr(z.gate,z.weight_private_ratio),
              'corr_core_vs_weight_private_ratio':corr(z.core_private_ratio,z.weight_private_ratio)}
        rec.append(entry)
    frame=pd.DataFrame(rec)
    write(frame,out(batch)/"correlation_seed.csv")
    write(by_seed(frame,["batch","seed","task"]),out(batch)/"correlation_summary.csv")
    pair=load(batch,"pairs_seed")
    allp=pair.query('level=="all"')
    spec=load(batch,'spectra_seed').query('level=="all"')
    contrasts=[]
    for space in ('weight','weight_private','core','core_private'):
        for key in (space+"_cos",space+"_joint_cos"):
            entry=[]
            for seed in SEEDS:
                sub=allp[allp.seed==seed]
                cc=sub[~sub.pair.str.contains('cmapss')][key].item()
                cr=sub[sub.pair.str.contains('cmapss')][key].mean()
                entry.append(dict(batch=batch,seed=seed,metric=key,contrast="CC_minus_mean_CR",delta=cc-cr))
            contrasts.extend(entry)
    for t in TASKS[batch]:
        for m in ["LoRA16","LoRA1"]:
            for key in ["e1","e4","e8","e12","r95","r99","stable_rank","effective_rank","ew_e1","ew_e4","ew_e8","ew_e12"]:
                tr=spec[spec.task==t].set_index('seed')[key]
                lo=spec[spec.method==m].set_index('seed')[key]
                for seed,v in (tr-lo).items():
                    contrasts.append(dict(batch=batch,seed=seed,metric=key,contrast=t+"_TR4_minus_"+m,delta=v))
    c=pd.DataFrame(contrasts)
    write(c,out(batch)/"contrasts_seed.csv")
    summary=by_seed(c,["batch","seed","metric","contrast"])
    signs=c.assign(positive=(c.delta>1e-12).astype(int),negative=(c.delta< -1e-12).astype(int))
    signs=signs.groupby(["batch","metric","contrast"],as_index=False)[['positive','negative']].sum()
    write(summary.merge(signs),out(batch)/"contrasts_summary.csv")


def profile_tables(batch):
    """Pool tasks (or task pairs) inside each training run before computing variability."""
    keys=["batch","seed","level","stratum"]
    frames=[]
    for table,metrics in [
            ("spectra",["e1","e4","e8","e9","e12","r95","r99","effective_rank","ew_e4"]),
            ("pairs",["weight_cos","weight_abs_cos","weight_joint_cos","weight_negative_fraction",
                      "weight_private_cos","weight_diff_fraction","weight_energy_fraction","weight_direction_fraction"]),
            ("contribution",["gate","weight_private_ratio","weight_joint_private_ratio","weight_opposing",
                             "weight_shrinks","weight_private_exceeds_effective"])]:
        df=load(batch,table+"_seed")
        if table=="spectra":
            df=df.query('method=="TR4"')
        grouped=df.groupby(keys,sort=False)
        assert grouped.size().eq(3).all()
        frames.append(grouped[metrics].mean())
    seed=pd.concat(frames,axis=1).reset_index()
    for col in ["weight_diff_fraction","weight_energy_fraction"]:
        check=seed.groupby(["seed","level"])[col].sum()
        assert np.allclose(check,1.,rtol=1e-10)
    write(seed,out(batch)/'profile_seed.csv')
    write(by_seed(seed,keys),out(batch)/'profile_summary.csv')


def diagnostics(batch):
    issues={}
    for sheet in ["spectra","cores","factors"]:
        df=load(batch,sheet)
        assert np.isfinite(df[["energy","sigma_min","sigma_max"]].to_numpy()).all()
        issues[sheet]=dict(n=len(df),zero_matrices=int(df.zero.sum()),sigma_count_in_bound=int(df.bound.sum()),
                           near_sigma=int(df.n_near_sigma.sum()),tiny_sigma=int(df.n_tiny_sigma.sum()),
                           below_bound=int((df.num_rank<df.bound).sum()),min_norm=float(df.fro.min()),
                           min_sigma=float(df.sigma_min.min()))
        if sheet=='spectra':
            issues[sheet]['by_method']={k:dict(n=len(u),zero=int(u.zero.sum()),near=int(u.n_near_sigma.sum()),
                                                tiny=int(u.n_tiny_sigma.sum()),min_norm=float(u.fro.min()))
                                         for k,u in df.groupby('method')}
    for sheet in ["contribution","pairs"]:
        df=load(batch,sheet)
        bad=(~np.isfinite(df.select_dtypes('number'))).sum()
        issues[sheet]=dict(n=len(df),undefined_metrics={k:int(v) for k,v in bad.items() if v})
    v=load(batch,'validation')
    issues["validation"]={k:dict(n=int(v[k].count()),max=float(v[k].max()),mean=float(v[k].mean()))
                          for k in v if k.endswith("_error")}
    issues["tolerances"]=dict(norm_absolute=TINY,near_sigma="max(1e-12, eps64*max(m,n)*sigma_max)",
                              tiny_sigma="max(near_sigma, 1e-6*sigma_max)")
    save_json(issues,out(batch)/'diagnostics.json')
    values={}
    for table in ["spectra","cores","factors","pairs","contribution","correlation","contrasts","truncation","profile"]:
        z=load(batch,table+"_summary")
        if "level" in z.columns:
            z=z[z.level=='all']
        values[table]=json.loads(z.to_json(orient="records",double_precision=14))
    save_json({'batch':batch,'diagnostics':issues,'overall':values},out(batch)/'summary.json')


def make_tables():
    for batch in BATCHES:
        truncations(batch)
        for table in ["spectra","cores","factors","pairs","contribution"]:
            summarize(batch,table)
            print(batch,table,'seed and sample-SD tables ready',flush=True)
        correlation_tables(batch)
        profile_tables(batch)
        diagnostics(batch)


if __name__=='__main__':
    make_tables()
