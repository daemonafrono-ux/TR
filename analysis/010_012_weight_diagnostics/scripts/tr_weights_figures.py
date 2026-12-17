#!/usr/bin/env python3
"""Render reproducible CPU-only matrix diagnostics, with vector text and graphics."""
from tr_weights_report import (np, BATCHES, COLORS, FIG, GROUPS, LABELS, TASKS, load)
import os
import tempfile

_mpl_config=tempfile.TemporaryDirectory(prefix="tr_weights_mpl_",dir=FIG.parents[1]/"logs")
os.environ["MPLCONFIGDIR"]=_mpl_config.name
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

INK="#172E43"
MUTED="#4A6076"
GRAY="#6A7886"
BORDER="#DEE5ED"
TASK_COLORS=COLORS[1:4]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,"axes.labelcolor":INK,
                     "axes.titlecolor":INK,"axes.titlesize":12,"axes.titleweight":"bold","axes.titlepad":10,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":BORDER,
                     "legend.frameon":False,"axes.axisbelow":True,"grid.color":BORDER,
                     "xtick.color":MUTED,"ytick.color":MUTED,"xtick.major.size":0,"ytick.major.size":0,
                     "grid.linewidth":.75,"lines.linewidth":2,"lines.markersize":4,
                     "figure.facecolor":"white","pdf.fonttype":42,"ps.fonttype":42,
                     "pdf.compression":7,"savefig.facecolor":"white"})


def title(fig,name,note):
    fig.text(.04,.973,name,fontsize=16,fontweight="bold",ha="left",va="top")
    fig.text(.04,.925,note,fontsize=10,ha="left",va="top",color=MUTED)


def save(fig,stem):
    FIG.mkdir(exist_ok=True,parents=True)
    for ext in ("pdf","png"):
        fig.savefig(FIG/(stem+"."+ext),dpi=210,metadata=({"CreationDate":None} if ext=="pdf" else None))
    plt.close(fig)
    print(stem,flush=True)


def line_band(ax,x,y,sd,color,label,style='-',marker=None,alpha=.14):
    ax.fill_between(x,y-sd,y+sd,color=color,alpha=alpha,lw=0)
    return ax.plot(x,y,c=color,ls=style,marker=marker,label=label)[0]


def energy():
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.3),sharex=True,sharey="row")
    fig.subplots_adjust(left=.085,right=.97,bottom=.11,top=.785,hspace=.24,wspace=.14)
    title(fig,"Single-matrix SVD retention",
          "All 192 sites use the same rank cap. Bands show ±1 sample SD across four seeds. TR4 averages the three tasks per seed.")
    for c,b in enumerate(BATCHES):
        table=load(b,"truncation_seed").query('level=="all"')
        lines=[]
        for j,(metric,ylabel,limits) in enumerate([
            ('energy_kept','Mean energy retained',(.70,1.013)),('joint_rel_error','Joint relative error',(-.015,.65))]):
            ax=axes[j,c]
            if j==0:
                ax.set_title("Batch "+b,loc="left")
            if c==0:
                ax.set_ylabel(ylabel)
            ax.grid(axis="y")
            ax.set_xscale('log',base=2)
            ax.set_xticks([1,2,4,8,12,16],['1','2','4','8','12','16'])
            ax.set_xlim(.96,16.7)
            ax.set_ylim(*limits)
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            if j==1:
                ax.set_xlabel("Retained rank per site")
            for m,color,style in zip(["LoRA1","LoRA16","TR4"],[GRAY,COLORS[0],COLORS[1]],['--','-','-']):
                seed=table[table.method==m].groupby(["k","seed"])[metric].mean()
                z=seed.groupby(level='k').agg(['mean','std'])
                marker='o' if m=='LoRA16' else ('s' if m=='TR4' else None)
                ln=line_band(ax,z.index,z['mean'],z['std'],color,m,style,marker)
                if j==0:
                    lines.append(ln)
    fig.legend(handles=lines,ncol=3,loc='upper right',bbox_to_anchor=(.98,.881))
    save(fig,'01_single_matrix_energy')


def group_errors():
    fig,axes=plt.subplots(1,2,figsize=(11.2,6.8),sharey=True)
    fig.subplots_adjust(left=.18,right=.965,bottom=.10,top=.786,wspace=.12)
    title(fig,"LoRA16 residuals after rank-4 truncation",
          "Each group uses the original TR site map. Error bars show ±1 sample SD across four seeds. Values refer to weights only.")
    for c,b in enumerate(BATCHES):
        ax=axes[c]
        q=load(b,"truncation_summary").query('level=="group" and method=="LoRA16" and k==4').set_index("stratum").loc[GROUPS]
        ax.set_title("Batch "+b,loc='left')
        for k in (3.5,7.5,11.5):
            ax.axhline(k,lw=.8,color=BORDER)
        y=np.arange(len(q))
        for j,(metric,lbl) in enumerate([("rel_error","Mean per site"),("joint_rel_error","Joint error")]):
            ax.errorbar(q[metric+"_mean"],y+(j-.5)*.32,xerr=q[metric+"_sd"],color=COLORS[j],
                        elinewidth=1.5,fmt=["o","s"][j],label=lbl,capsize=2.5,markersize=5)
        ax.set_yticks(y,[LABELS[k] for k in GROUPS])
        ax.set_ylim(13.55,-.55)
        ax.set_xlim(0,.308)
        ax.set_xticks(np.arange(0,.31,.05))
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_xlabel('Relative Frobenius error')
        ax.grid(axis="x")
    fig.legend(*axes[1].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.881),ncol=2)
    save(fig,'02_lora16_rank4_error')


def distributions():
    fig,axes=plt.subplots(2,1,figsize=(11.2,7.6),sharex=True)
    fig.subplots_adjust(left=.20,right=.968,bottom=.09,top=.81,hspace=.30)
    title(fig,"Effective rank of the learned weight updates",
          "Each dot is one of 192 sites averaged over four seeds. Boxes span the middle 50% of sites. Black bars mark medians.")
    rng=np.random.default_rng(17)
    for ax,b in zip(axes,BATCHES):
        z=load(b,'spectra_summary').query('level=="site"')
        ax.set_title("Batch "+b,loc="left")
        tasks=TASKS[b]
        series=[("LoRA1","all",GRAY),("LoRA16","all",COLORS[0])]+[("TR4",t,c) for t,c in zip(tasks,TASK_COLORS)]
        labels=[]
        for j,(m,t,c) in enumerate(series):
            vals=z[(z.method==m)&(z.task==t)].effective_rank_mean.to_numpy()
            labels.append(m if t=="all" else "TR4  "+LABELS[t])
            assert len(vals)==192
            ax.scatter(vals,j+rng.uniform(-.255,.255,len(vals)),s=10,color=c,alpha=.33,
                       edgecolor="none",rasterized=False)
            ax.boxplot(vals,positions=[j],orientation="horizontal",widths=.44,
                       showfliers=False,manage_ticks=False,patch_artist=True,
                       boxprops=dict(facecolor=mpl.colors.to_rgba(c,.11),edgecolor=c,linewidth=1.25),
                       medianprops=dict(lw=2,color=INK),whiskerprops=dict(color=c),
                       capprops=dict(color=c))
        ax.set_yticks(range(5),labels)
        ax.set_ylim(4.5,-.5)
        ax.set_xlim(.75,9.2)
        ax.set_xticks(np.arange(1,10))
        ax.grid(axis="x")
    axes[-1].set_xlabel("Effective rank from entropy of squared singular values")
    save(fig,'06_effective_rank')


def heatmaps():
    fig,axes=plt.subplots(2,2,figsize=(10.8,8.4))
    fig.subplots_adjust(left=.145,right=.91,bottom=.075,top=.813,hspace=.39,wspace=.42)
    title(fig,"Task similarity of TR4 updates",
          "Signed Frobenius cosine, averaged by site within seed. Cells show mean ± sample SD over four seeds. Rows use separate scales.")
    configs=[
        ("weight_cos","Effective update",.84,1.,["#eff6ff","#89B5E2",COLORS[0]]),
        ("weight_private_cos","Gated private update",-.2,.2,["#AA4E06","#F8F9F9",COLORS[2]])]
    for i,(metric,label,lo,hi,palette) in enumerate(configs):
        cmap=LinearSegmentedColormap.from_list("heat"+str(i),palette)
        norm=mpl.colors.Normalize(lo,hi)
        for j,b in enumerate(BATCHES):
            ax=axes[i,j]
            t=TASKS[b]
            labels=[LABELS[k] for k in t]
            q=load(b,"pairs_summary").query('level=="all"').set_index("pair")
            ax.set_title(f"{b}   {label}",loc="left")
            for row in range(3):
                for col in range(3):
                    x,y=col,row
                    if row==col:
                        shade="#F0F3F7"
                        textcolor=MUTED
                        top="1.000"
                        bottom=""
                    else:
                        key=" / ".join([t[min(x,y)],t[max(x,y)]])
                        mu=q.loc[key,metric+"_mean"]
                        sd=q.loc[key,metric+"_sd"]
                        shade=cmap(norm(mu))
                        textcolor="white" if (i==0 and norm(mu)>.72) or (i==1 and abs(mu)>.135) else INK
                        top=f"{mu:.3f}".replace('-','−')
                        bottom=f"± {sd:.3f}"
                    ax.add_patch(Rectangle((x-.5,y-.5),1,1,facecolor=shade,edgecolor="white",linewidth=2))
                    ax.text(x,y-(.115 if bottom else 0),top,ha="center",va="center",fontsize=12,
                            fontweight="bold" if bottom else "normal",color=textcolor)
                    if bottom:
                        ax.text(x,y+.16,bottom,ha="center",va="center",fontsize=9,color=textcolor)
            ax.set_xlim(-.5,2.5)
            ax.set_ylim(2.5,-.5)
            ax.set_xticks(range(3),labels)
            ax.set_yticks(range(3),labels)
            for spine in ax.spines.values():
                spine.set_visible(False)
        pos=axes[i,1].get_position()
        cax=fig.add_axes([.925,pos.y0,.013,pos.height])
        bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,ticks=np.linspace(lo,hi,5))
        bar.solids.set_rasterized(False)
    save(fig,'07_task_cosines')


def depth():
    fig,axes=plt.subplots(4,2,figsize=(11.2,10),sharex=True,sharey="row")
    fig.subplots_adjust(left=.10,right=.972,bottom=.068,top=.838,hspace=.35,wspace=.115)
    title(fig,"Task gates and private residuals by depth",
          "Lines show site means per transformer block. Bands show ±1 sample SD across four seeds. Ratios use the gated weight update.")
    for j,b in enumerate(BATCHES):
        q=load(b,'contribution_summary').query('level=="stack_depth"')
        for i,(stack,metric) in enumerate([('encoder','gate'),('decoder','gate'),
                                           ('encoder','weight_private_ratio'),('decoder','weight_private_ratio')]):
            ax=axes[i,j]
            is_gate=metric=='gate'
            if i==0:
                ax.set_title("Batch "+b,loc="left",pad=17)
            ax.grid(axis="y")
            ax.set_xlim(.8,12.2)
            ax.set_xticks(range(1,13))
            if j==0:
                ax.set_ylabel("Mean gate" if is_gate else "Private / effective")
            ax.text(.98,.98,stack.capitalize(),ha="right",va="top",transform=ax.transAxes,color=MUTED,fontsize=9)
            x=np.arange(1,13)
            order=[stack+"-"+str(k) for k in x]
            if is_gate:
                ax.set_ylim(.495,.591)
                ax.axhline(.5,ls=':',color=GRAY,lw=1)
            else:
                ax.set_ylim(0,.89)
            for k,(t,color) in enumerate(zip(TASKS[b],TASK_COLORS)):
                seq=q[q.task==t].set_index("stratum").loc[order]
                line_band(ax,x,seq[metric+"_mean"].to_numpy(),seq[metric+"_sd"].to_numpy(),color,
                          LABELS[t],marker=['o','s','^'][k],alpha=.13)
            if i==3:
                ax.set_xlabel("Block index")
        axes[0,j].legend(loc='lower right',bbox_to_anchor=(1.02,1.07),ncol=3,columnspacing=1.05,handlelength=1.9,
                         fontsize=9,borderpad=.15)
    save(fig,'08_gate_private_by_depth')


if __name__=="__main__":
    for chart in (energy,group_errors,distributions,heatmaps,depth):
        chart()
