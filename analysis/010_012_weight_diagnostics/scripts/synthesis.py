"""Produce paired 14-group tables and summary figures, with independent checks across analyses."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
D=Path(__file__).resolve().parents[1]
R=D/'results'
C=R/'capacity'
F=D/'figures'/'capacity'
F.mkdir(exist_ok=True)
batches=['010','012']
names={stack+'__'+p:label+'-'+p.upper() for stack,label in [('encoder__self_attn','Encoder'),('decoder__self_attn','Decoder'),('decoder__cross_attn','Cross')] for p in 'qkvo'}
names.update({'ffn__wi':'FFN-wi','ffn__wo':'FFN-wo'})
methods=['LoRA16','LoRA1','TR4']
def load(f):
    return pd.read_csv(f,dtype={'batch':str})
def save(fig,n):
    for ext in ['png','pdf']:
        fig.savefig(F/(n+'.'+ext),dpi=195,bbox_inches='tight')
    plt.close(fig)
def records(df):
    return json.loads(df.to_json(orient='records',double_precision=12))
def stats(df,keys,cols,name):
    g=df.groupby(keys)
    assert (g.size()==4).all()
    y=g[cols].agg(['mean','std'])
    y.columns=['_'.join(c) for c in y]
    y=y.reset_index()
    y.to_csv(C/(name+'_summary.csv'),index=False)
    df.to_csv(C/(name+'_seed.csv'),index=False)
    return y
m=load(C/'mode_seed.csv').query("task in ['all','pooled']")
g=load(C/'group_seed.csv')
a=load(C/'candidate_summary.csv').query("subset=='all'")
l=load(C/'candidate_seed.csv').query("subset=='all'")
dc=load(C/'design_summary.csv')
audit=[]
sims=[]
st=[]
orig=[]
for b in batches:
    q=R/b
    pt=load(q/'tr_weights'/'spectra.csv')
    assert len(pt)==3840 and pt.zero.sum()==0
    s=load(q/'tr_weights'/'spectra_seed.csv').query('level=="all"')
    st.append(s)
    orig.append(load(q/'inventory'/'summary.csv').assign(batch=b))
    for algo,folder in [('LoRA16','joint'),('LoRA1','joint_lora1')]:
        f=q/folder
        anchor=m[(m.batch==b)&(m.method==algo)]
        def compare(df,ref,keys,cols,label):
            x=df.set_index(keys)[cols].sort_index()
            y=ref.set_index(keys)[cols].sort_index()
            assert x.index.equals(y.index) and x.index.is_unique
            err=(x-y).abs().max().max()
            assert np.isfinite(x.values).all() and np.isfinite(y.values).all() and err<1e-9,(label,err)
            audit.append(dict(batch=b,method=algo,check=label,values=x.size,max_abs_error=err))
        common=['seed','group','basis']
        compare(anchor.query('side!="layer"'),load(f/'joint_by_seed.csv').query('strategy=="ffn_cross"'),
                common+['side'],['E'+str(k) for k in (1,2,4,8,9,12,16,24,32,48,64)]+['R90','R95','R99'],'side spectra')
        compare(anchor.query('side=="layer"'),load(f/'layer_mode_by_seed.csv').query('strategy=="ffn_cross"'),
                common,['E4','E9','E16','R95','R99'],'layer unfolding')
        compare(g[(g.batch==b)&(g.method==algo)&(g.k!=20)].rename(columns={'dual_energy':'energy'}),
                load(f/'reconstruction_by_seed.csv').query('strategy=="ffn_cross" and method=="both" and k in [4,8,9,12,16,24]'),
                common+['k'],['energy'],'two-sided projections')
        sim=load(f/'similarity_by_seed.csv').query("strategy=='ffn_cross' and relation in ['all','adjacent','nonadjacent_same_family','cross_family']")
        cols=['input_abs','output_abs','rank1_abs','rank1_signed','full_cosine']
        sim=sim.groupby(['seed','relation'])[cols].mean().reset_index()
        sims.append(sim.assign(batch=b,method=algo))
checks=pd.DataFrame(audit)
checks.to_csv(C/'crosscheck.csv',index=False)
print('Independent checks',checks['values'].sum(),checks.max_abs_error.max())
sim=stats(pd.concat(sims),['batch','method','relation'],cols,'similarity_macro')
single=stats(pd.concat(st),['batch','method','task'],['e1','e2','e4','e8','e12','e16','r90','r95','r99','stable_rank','effective_rank','ew_e1','ew_e4'],'single')
idcols=['batch','method','basis','seed','group','layers']
w=m.pivot(index=idcols,columns='side',values=['R90','R95','R99','E4','E8','E9','E12','E16','E24','E32','E48','E64'])
w.columns=[b+'_'+a for a,b in w.columns]
w=w.reset_index()
w=w.merge(g[g.k==16][idcols+['dual_energy']],on=idcols,validate='1:1')
w['label']=w.group.map(names)
for k in [90,95,99]:
    w[f'both_R{k}_pass']=(w[f'input_R{k}'].le(16)&w[f'output_R{k}'].le(16)).astype(int)
    w[f'dual_{k}_pass']=(w.dual_energy>=k/100-1e-12).astype(int)
summary=stats(w,['batch','method','basis','group','label','layers'],[c for c in w if c not in idcols+['label']],'dimensions')
summary['order']=summary.group.map({g:i for i,g in enumerate(names)})
s=summary.sort_values('order')
cols=['input_R95','output_R95','input_R99','output_R99','input_R90','output_R90']
def pm(row,c):
    return f'{row[c+"_mean"]:.2f}±{row[c+"_std"]:.2f}'
def table(b,method,basis):
    z=s[(s.batch==b)&(s.method==method)&(s.basis==basis)]
    assert len(z)==14
    rows=['| 分组 | 输入 R95 | 输出 R95 | 输入 R99 | 输出 R99 | 16 维两侧达 95% | 双侧投影达 95% | 输入 R90 | 输出 R90 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,x in z.iterrows():
        vals=[pm(x,c) for c in cols]
        n=round(4*x.both_R95_pass_mean)
        status='是' if n==4 else '否' if not n else '部分'
        rows.append('| '+' | '.join([x.label,*vals[:4],f'{status} {n}/4',f'{round(4*x.dual_95_pass_mean)}/4',*vals[4:]])+' |')
    return '\n'.join(rows)
text=['# 14 组共享维度需求','同一组内按实际位置拼接。表中是四种子均值 ± 样本标准差，维度按每个种子分别取整数后汇总。两侧达标要求同一种子的输入、输出各自 R95 ≤ 16。双侧投影是将两组基同时作用在权重上后再算保留比例，条件更严。通过次数仅描述该几何标准。TR4 是三个任务的实际更新一起拼接，天然受限于 16 维。','[完整 CSV](results/capacity/dimensions_summary.csv) 包含两种口径的 E4 到 E64、各阈值通过率和层展开量。[逐种子 CSV](results/capacity/dimensions_seed.csv) 保留整数维度。']
for basis in ['raw','unit']:
    for algo in methods:
        for b in batches:
            text.extend([f'## {b} A · {algo} · '+('原始权重' if basis=='raw' else '逐矩阵归一化'),table(b,algo,basis)])
(D/'DIMENSIONS.md').write_text('\n\n'.join(text)+'\n')
for basis in ['raw','unit']:
    fig,axes=plt.subplots(1,3,figsize=(12,6.8),layout='constrained',sharey=True)
    for ax,algo in zip(axes,methods):
        z=s[(s.method==algo)&(s.basis==basis)]
        arr=np.hstack([z[z.batch==b][['input_R95_mean','output_R95_mean']].to_numpy() for b in batches])
        im=ax.pcolormesh(arr,cmap='YlGnBu',vmin=0,vmax=52,edgecolors='white',linewidth=.6)
        ax.set_ylim(14,0)
        ax.set_yticks(np.arange(14)+.5,list(names.values()))
        ax.set_xticks(np.arange(4)+.5,['010 in','010 out','012 in','012 out'])
        ax.tick_params(length=0,pad=6)
        ax.set_title(algo if algo!='TR4' else 'TR4 · all three tasks',weight='bold')
        ax.axvline(2,c='#374954',lw=1.1)
        for y in [4,8,12]: ax.axhline(y,c='#374954',lw=1.1)
        for (i,j),v in np.ndenumerate(arr):
            ax.text(j+.5,i+.5,f'{v:.1f}',ha='center',va='center',color='white' if v>=30 else '#0c2539',weight='bold' if v>16 else 'normal')
    fig.colorbar(im,ax=axes,shrink=.76,label='Mean dimension for 95% energy').solids.set_rasterized(False)
    fig.suptitle('Shared input and output dimensions  /  '+('original weights' if basis=='raw' else 'unit Frobenius norm')+'  /  bold > 16',fontsize=14)
    save(fig,'r95_'+basis)
fig,axes=plt.subplots(2,2,figsize=(11,7.1),layout='constrained',sharex=True,sharey=True)
for i,b in enumerate(batches):
    for j,basis in enumerate(['raw','unit']):
        ax=axes[i,j]
        for algo,color,mark in zip(methods,['#904328','#147784','#574095'],['o','s','^']):
            z=a[(a.batch==b)&(a.method==algo)&(a.basis==basis)&(a.k<=16)].sort_values('k')
            ax.errorbar(z.k,100*z.dual_energy_mean,yerr=100*z.dual_energy_std,label=algo,marker=mark,c=color,capsize=3,lw=1.8)
        ax.set_xticks([4,8,9,12,16])
        ax.set_ylim(8,104)
        ax.grid(axis='y',alpha=.25)
        ax.set_title(b+' A   /   '+['original weights','unit Frobenius norm'][j])
        if j==0: ax.set_ylabel('Energy retained (%)')
        if i==1: ax.set_xlabel('Shared width per side')
axes[0,0].legend(loc='lower right',frameon=False,fontsize=9)
fig.suptitle('Two-sided projections in each model’s own bases  /  ffn_cross  /  mean ± SD',fontsize=14)
save(fig,'own_geometry')
digest=dict(scope='CPU-only 100-epoch A checkpoints, no model inference or training in phase 1',seeds=[7,42,3407,2025],
            definitions=dict(raw='energy-weighted',unit='normalize each update before SVD',TR4='pooled tasks for shared modes',sd='sample sd across 4 independent seeds',dual_energy='projection of each set in its own joint bases; not performance',fixed_three='rank cap on vectorized layers applied after fixed two-sided projection; relaxed TR'),
            audit=records(checks),historical_archives=records(pd.concat(orig)),single=records(single),similarity=records(sim),
            candidates=records(a),designs=records(dc),dimensions=records(s[['batch','method','basis','label']+[c for c in summary if c.endswith(('_mean','_std')) and ('_R' in c or 'dual_' in c)]]))
(D/'summary.json').write_text(json.dumps(digest,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
