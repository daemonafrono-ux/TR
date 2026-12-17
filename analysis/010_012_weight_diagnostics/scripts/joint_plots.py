"""Create vector PDF and matching PNG panels from seed summaries. No model access."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import argparse
import math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'figures'/'joint'
DEST.mkdir(exist_ok=True,parents=True)
BLUE,ORANGE,GREEN,PURPLE='#2563A6','#D97706','#008579','#8053AD'
TEXT='#152D46'
MUTED='#47627D'
GRID='#DCE4ED'
POLICIES={'separate':16,'ffn_cross':14,'self_attn_cross':10,'attn_cross':6}
PALETTE=dict(zip(POLICIES,[BLUE,ORANGE,GREEN,PURPLE]))
K=[1,2,4,8,9,12,16,24,32,48,64]
PROJ=['q','k','v','o','wi','wo']
NAMES={'encoder__self_attn':'Encoder self','decoder__self_attn':'Decoder self','decoder__cross_attn':'Decoder cross',
       'self_attn':'Self, E + D','attn':'All attention','encoder__ffn':'Encoder FFN','decoder__ffn':'Decoder FFN','ffn':'FFN, E + D'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':GRID,'axes.linewidth':.8,'axes.labelcolor':TEXT,'xtick.color':MUTED,'ytick.color':MUTED,
        'xtick.major.size':3,'ytick.major.size':3,'axes.titleweight':'semibold','axes.titlecolor':TEXT,'text.color':TEXT,
        'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','axes.axisbelow':True})
COLORMAP=LinearSegmentedColormap.from_list('joint',['#F6FAFD','#D0E9F2','#72BDBE',GREEN,BLUE,'#191F57'])


def order(groups):
    def key(g):
        family,which=g.rsplit('__',1)
        return list(NAMES).index(family),PROJ.index(which)
    return sorted(groups,key=key)


def title(g):
    family,which=g.rsplit('__',1)
    return NAMES[family]+'  ·  '+which.upper()


def export(fig,stem):
    fig.savefig(DEST/f'{stem}.pdf',bbox_inches='tight',pad_inches=.14)
    fig.savefig(DEST/f'{stem}.png',bbox_inches='tight',pad_inches=.14,dpi=205)
    plt.close(fig)
    print(stem,flush=True)


def directory(batch,rank):
    return ROOT/'results'/batch/('joint' if rank==16 else 'joint_lora1')


def curves(batch,rank):
    src=pd.read_csv(directory(batch,rank)/'joint_summary.csv')
    lines=[('raw','input',BLUE,'-','Input, raw'),('raw','output',ORANGE,'-','Output, raw'),
           ('unit','input',GREEN,'--','Input, unit norm'),('unit','output',PURPLE,'--','Output, unit norm')]
    for policy,count in POLICIES.items():
        df=src[src.strategy==policy]
        keys=order(df.group.unique())
        assert len(keys)==count
        cols=3 if count==6 else 4
        rows=math.ceil(len(keys)/cols)
        height=2.68*rows+1.7
        fig,axes=plt.subplots(rows,cols,figsize=(3.64*cols,height),squeeze=False)
        fig.subplots_adjust(left=.052,right=.993,top=1-1.37/height,bottom=.58/height,hspace=.46,wspace=.23)
        fig.text(.027,1-.20/height,f'Joint SVD energy    /    LoRA{rank}    /    {batch}',fontsize=17,weight='bold',va='center')
        fig.text(.983,1-.20/height,f'{policy}   ·   {count} groups',color=MUTED,ha='right',va='center',fontsize=12)
        handles=[Line2D([],[],color=c,ls=sty,lw=2,label=lab) for _,_,c,sty,lab in lines]
        fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,1-.37/height))
        for ax,g in zip(axes.flat,keys):
            q=df[df.group==g]
            ax.set_title(title(g),fontsize=10.5,pad=6)
            ax.set_xscale('log',base=2)
            ax.set_xticks([1,2,4,8,16,32,64],labels=['1','2','4','8','16','32','64'])
            ax.set_xlim(.97,66)
            ax.set_ylim(0,1.035)
            ax.set_yticks([0,.25,.5,.75,1],labels=['0','.25','.50','.75','1'])
            ax.grid(axis='y',color=GRID,lw=.7)
            ax.axvline(16,color=MUTED,lw=1.05,ls=':')
            ax.axhline(.95,color=MUTED,lw=.8,ls=':')
            for basis,side,c,sty,_ in lines:
                sel=q[(q.basis==basis)&(q.side==side)]
                assert len(sel)==1 and sel.seeds.item()==4
                y=np.array([sel[f'E{k}_mean'].item() for k in K])
                err=np.array([sel[f'E{k}_sd'].item() for k in K])
                ax.fill_between(K,(y-err).clip(0,1),(y+err).clip(0,1),color=c,alpha=.12,lw=0)
                ax.plot(K,y,ls=sty,color=c,lw=1.65,marker='o' if basis=='raw' else 's',ms=2.4)
            ax.tick_params(labelsize=8.5)
        for ax in list(axes.flat)[len(keys):]:
            ax.axis('off')
        fig.text(.5,.12/height,'Shared width k (log scale)    ·    Mean ± 1 sample SD across four seeds    ·    Guides at k = 16 and 95% energy',ha='center',fontsize=9.3,color=MUTED)
        fig.text(.003,.5,'Cumulative energy',rotation=90,va='center',fontsize=11)
        export(fig,f'fig3_{batch}_lora{rank}_{policy}')


def errors(batch):
    fig,axes=plt.subplots(2,2,figsize=(12.8,8.8))
    fig.subplots_adjust(left=.075,right=.993,top=.823,bottom=.1,hspace=.32,wspace=.14)
    fig.text(.018,.96,f'Two-sided reconstruction error    /    {batch}',fontsize=18,weight='bold')
    fig.text(.98,.96,'192 updates   ·   lower is better',color=MUTED,ha='right',fontsize=11)
    handles=[Line2D([],[],color=c,marker='o',ms=4,lw=2,label=f'{p} ({POLICIES[p]})') for p,c in PALETTE.items()]
    handles.append(Line2D([],[],color=TEXT,ls='--',marker='s',ms=4,lw=1.4,label='Independent'))
    fig.legend(handles=handles,ncol=5,loc='upper center',bbox_to_anchor=(.5,.938),columnspacing=1.3,fontsize=9.5)
    for i,rank in enumerate([16,1]):
        data=pd.read_csv(directory(batch,rank)/'policies_summary.csv')
        for j,basis in enumerate(['raw','unit']):
            ax=axes[i,j]
            sub=data[(data.basis==basis)&(data.subset=='all')]
            ax.set_title(f'LoRA{rank}    /    '+('Raw energy' if j==0 else 'Unit norm per update'),pad=8,fontsize=12)
            ax.set_xlim(.5,32.5)
            ax.set_ylim(-.036,1.01)
            ax.grid(axis='y',color=GRID,lw=.75)
            ax.axvline(16,ls=':',lw=1,color=MUTED)
            ax.set_xticks([1,4,8,9,12,16,24,32])
            ax.tick_params(labelsize=9)
            for p,c in [*PALETTE.items(),('independent',TEXT)]:
                indep=p=='independent'
                sel=sub[(sub.strategy==('ffn_cross' if indep else p))&(sub.method==('independent' if indep else 'both'))].sort_values('k')
                x=sel.k.to_numpy()
                y=sel.error_mean.to_numpy()
                err=sel.error_sd.to_numpy()
                ax.fill_between(x,(y-err).clip(0,1),(y+err).clip(0,1),color=c,lw=0,alpha=.14)
                ax.plot(x,y,color=c,lw=1.55 if indep else 2,marker='s' if indep else 'o',ls='--' if indep else '-',ms=4)
            if not j:
                ax.set_ylabel('Relative Frobenius error')
            if i:
                ax.set_xlabel('Shared width or independent rank k')
    fig.text(.5,.017,'Mean ± 1 sample SD across four seeds. Each point uses its own SVD bases. Group counts differ, so equal width has unequal cost.',ha='center',color=MUTED,fontsize=9.7)
    export(fig,f'fig4_{batch}_reconstruction')


def heatmaps(batch,rank):
    data=pd.read_csv(directory(batch,rank)/'pairs_summary.csv')
    metrics={'input_abs':'Input directions   |cos|','output_abs':'Output directions   |cos|','rank1_abs':'Rank-one matrices   |cos|'}
    for policy in ['ffn_cross','attn_cross']:
        if policy=='attn_cross' and rank==16:
            metrics.update(in_sub4='Input subspaces   ·   top 4',out_sub4='Output subspaces   ·   top 4')
        df=data[data.strategy==policy]
        keys=order(df.group.unique())
        cols=4 if policy=='ffn_cross' else 3
        rows=math.ceil(len(keys)/cols)
        height=rows*3.0+1.65
        for metric,desc in metrics.items():
            fig,axes=plt.subplots(rows,cols,figsize=(cols*3.35+.6,height),squeeze=False)
            fig.subplots_adjust(left=.033,right=.94,top=1-.99/height,bottom=.55/height,wspace=.10,hspace=.37)
            fig.text(.025,1-.20/height,desc,fontsize=16,weight='bold',va='center')
            fig.text(.977,1-.20/height,f'{batch}   /   LoRA{rank}   /   {policy}',color=TEXT,ha='right',va='center',fontsize=11.5)
            fig.text(.025,1-.49/height,'Mean across four seeds. Blocks mark stacks. E = encoder, D = decoder, X = decoder cross-attention.',color=MUTED,va='center',fontsize=9.6)
            for ax,g in zip(axes.flat,keys):
                q=df[df.group==g]
                n=int(q.layers.iloc[0])
                assert len(q)==n*(n-1)//2 and q.seeds.min()==4
                m=np.eye(n)
                xy=(q.index_i.to_numpy()-1,q.index_j.to_numpy()-1)
                m[xy]=m[xy[::-1]]=q[f'{metric}_mean'].to_numpy()
                im=ax.pcolormesh(np.arange(n+1),np.arange(n+1),m,norm=PowerNorm(.50,0,1,clip=True),
                                cmap=COLORMAP,shading='flat',edgecolors='face',lw=.08,antialiased=False)
                ax.set_xlim(0,n)
                ax.set_ylim(n,0)
                ax.set_aspect('equal')
                ax.set_title(title(g),fontsize=10.7,pad=6)
                if n==12:
                    xs,labels=[.5,5.5,11.5],['1','6','12']
                else:
                    xs=[i+.5 for i in range(0,n,12)]+[n-.5]
                    labels=[s+'1' for s in 'EDX'[:n//12]]+['EDX'[n//12-1]+'12']
                ax.set_xticks(xs,labels=labels)
                ax.set_yticks(xs,labels=labels)
                ax.tick_params(labelsize=8.4,length=2,pad=2)
                for v in range(12,n,12):
                    ax.axvline(v,color=TEXT,lw=.75)
                    ax.axhline(v,color=TEXT,lw=.75)
            for ax in list(axes.flat)[len(keys):]:
                ax.axis('off')
            cb=fig.colorbar(im,cax=fig.add_axes([.953,.235,.012,.52]),ticks=[0,.01,.04,.09,.16,.25,.36,.49,.64,.81,1])
            cb.solids.set_rasterized(False)
            cb.ax.tick_params(labelsize=8)
            cb.set_label('Mean overlap' if 'sub' in metric else 'Mean absolute cosine',fontsize=9.6)
            fig.text(.5,.095/height,'Layer depth on both axes. Color uses a square-root scale. Diagonal = 1, omitted from pair summaries.',ha='center',color=MUTED,fontsize=9.4)
            export(fig,f'fig5_{batch}_lora{rank}_{policy}_{metric}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches',nargs='+',choices=['010','012'],default=['010','012'])
    parser.add_argument('--ranks',nargs='+',type=int,choices=[1,16],default=[16,1])
    args=parser.parse_args()
    for batch in args.batches:
        errors(batch)
        for rank in args.ranks:
            curves(batch,rank)
            heatmaps(batch,rank)
