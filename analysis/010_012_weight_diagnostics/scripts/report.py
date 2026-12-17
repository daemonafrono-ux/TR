"""Main Chinese research report. Frozen interpretations pertain to these 24 archived runs."""
from pathlib import Path
import os,json
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
D=Path(__file__).resolve().parents[1]
C=D/'results'/'capacity'
def get(f):
    return pd.read_csv(C/(f+'.csv'),dtype={'batch':str})
def ms(x,k,r=100,n=2):
    return f'{x[k+"_mean"]*r:.{n}f} ± {x[k+"_std"]*r:.{n}f}'
def row(df,**kw):
    for k,v in kw.items():
        df=df[df[k]==v]
    assert len(df)==1,kw
    return df.iloc[0]
def grid(head,rows):
    return '\n'.join(['| '+' | '.join(str(v) for v in r)+' |' for r in [head,['---']*len(head),*rows]])
def fig(f,txt):
    return f'![{txt}](figures/{f}.png)\n\n[矢量 PDF](figures/{f}.pdf)'
def csv(df):
    return json.loads(df.to_json(orient='records',double_precision=12))
batches=['010','012']
width=get('wide_summary')
selection=get('selection_summary')
matched=get('equal_cost_summary')
single=get('single_summary')
cand=get('candidate_summary')
chosen=get('selected_widths')
pick=chosen.query("criterion in ['balanced','expanded'] and strategy=='separate'")
assert len(pick)==512
assert (pick.k==np.where(pick.group=='decoder__ffn__wo',8,12)).all()
assert pick.trainable.eq(425280).all()
summary=json.loads((D/'summary.json').read_text())
summary.update(wide_curves=csv(width),matched_cost=csv(matched),seed_holdout=csv(selection),
    candidate_for_future_test=dict(strategy='separate',default_ranks=[4,4,3],exception={'decoder__ffn__wo':[4,4,2]},params=425280,
    control=dict(strategy='ffn_cross',default_ranks=[4,4,3],exception={'ffn__wi':[4,4,6],'ffn__wo':[4,4,5]},params=425280)),
    scope_limit='Weights only. Earlier partial CPU evaluation was stopped and excluded. No GPU, training or phase 2.',
    interpretations=dict(H1='单层低有效秩成立，不能证明高秩训练冗余',H2='层间方向差异强，性能瓶颈待验证',H3='分组差异强，值得比较非均匀配置',H4='私有方向差异存在，共享核限制性能证据不足'))
for b in batches:
    data=D/'results'/b
    summary[b]=dict(tr=json.loads((data/'tr_weights'/'summary.json').read_text()),
        joint={p:json.loads((data/p/'overview.json').read_text()) for p in ['joint','joint_lora1']})
(D/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
chart,axes=plt.subplots(2,2,figsize=(11,7.8),layout='constrained')
for j,b in enumerate(batches):
    ax=axes[0,j]
    w=width.query("method=='LoRA16' and basis=='raw' and strategy=='ffn_cross' and batch==@b and k!=9")
    for col,name,color in [('dual_energy','Two-sided','#167678'),('fixed_layer16','Plus layer rank ≤16','#933f26'),('upper_bound','Three-mode ceiling','#655095')]:
        ax.plot(w.k,w[col+'_mean']*100,'o-' if col!='upper_bound' else '--',lw=1.8,ms=4,color=color,label=name)
    ax.set_xticks([4,8,12,16,24,32,48,64])
    ax.set_xlabel('Shared input and output width')
    ax.set_title(b+' A   /   LoRA16   /   ffn_cross',weight='bold')
    ax.set_ylim(20,103)
    ax.grid(axis='y',alpha=.2)
    if j==0:
        ax.legend(loc='lower right',frameon=False,fontsize=9)
        ax.set_ylabel('Raw energy retained (%)')
    ax=axes[1,j]
    for t,(col,name,color) in enumerate([('ffn_cross_dual_energy','Combined · two sides','#78aba8'),('ffn_cross_fixed_layer16','Combined · layer cap','#9c5034'),('separate_fixed_layer16','Split · layer cap','#49377d')]):
        q=matched.query("batch==@b and basis=='raw' and method=='LoRA16' and subset=='all'").sort_values('params')
        ax.errorbar(np.arange(3)+(t-1)*.13,q[col+'_mean']*100,yerr=q[col+'_std']*100,capsize=3,marker='o',ls='none',color=color,label=name)
    ax.set_xticks([0,1,2],['379,200','425,280','440,640'])
    ax.set_ylim(70,100)
    ax.set_xlim(-.45,2.45)
    ax.grid(axis='y',alpha=.2)
    ax.set_xlabel('Trainable parameters  /  attention width fixed at 12')
    if j==0:
        ax.set_ylabel('Raw energy retained (%)')
        ax.legend(loc='lower right',frameon=False,fontsize=8)
chart.suptitle('Layer capacity changes the FFN comparison  /  four-seed averages',fontsize=15)
for ext in ('png','pdf'):
    chart.savefig(D/'figures'/'capacity'/('layer_cost.'+ext),dpi=200,bbox_inches='tight')
plt.close(chart)
blocks=[]
put=lambda t:blocks.append(t.strip())
put("""
# TR 第一阶段 CPU 权重诊断 · 010 A 与 012 A

**建议首先比较相同参数量下的 FFN 分组与分模块秩。** 单层低秩的结论可以复现，但各层的主方向没有集中在同一组基上。两批 LoRA16 独立截到秩 4 的总体误差只有 5.25% 和 5.07%，按现有 14 组共享 16 维输入和输出基，误差增至 40.22% 和 37.41%。这两项均为相对 Frobenius 范数误差。

**TR4 有能力学到比 LoRA16 更分散的单层谱，同时整个组实际只用到很集中的方向。** 这两个观察可以同时成立。最值得区分的是层间独立性、任务差异和训练后的谱集中程度。对预测最重要的低能量方向、优化路径及任务冲突，本次不能直接判断。

[14 组完整 R90、R95、R99 表](DIMENSIONS.md) · [联合 SVD 与方向热图](JOINT.md) · [单层、层核与私有更新](TR_WEIGHTS.md) · [归档核验](INVENTORY.md) · [机器可读汇总](summary.json)

## 一、范围与证据边界

原始 100 轮实验中，按验证集 selection_score 选出的最佳检查点共 24 个。每批 3 种适配器，种子为 7、42、3407、2025。统一使用冻结 T5-base 原生输出头，输出方式为 A，即 numeric_expectation。数据为 CWRU-v2、C-MAPSS-v2 和第三项任务，010 为 PSM-old，012 为 TEP。排除 C 方式、稀疏路由、追加训练和其他批次。参数量包含共享的 22,272 个时序投影参数。

本阶段仅在 CPU 单线程进程中读取权重，使用 map_location="cpu"，设置 CUDA_VISIBLE_DEVICES 为空。未启动训练、微调或第二阶段。范围变更前按原要求启动的 CPU 校验已停止，已产生的部分预测移出本目录，未参与本报告。第一阶段仅以小随机张量核对适配器代数，未运行完整模型推理。下述历史性能只用于交代研究背景，来自原有 CSV。

- 核对了冻结运行时、模型指纹、任务和切分、24 个最佳检查点索引、2,400 条逐轮验证记录与 72 份原有预测表。完整路径、轮次及哈希见[清单](configs/inventory.json)。
- 重构 LoRA1 与 LoRA16 各 1,536 个位置、TR4 共 4,608 个任务位置。完整更新均非零。FP64 低秩代数与 grouped_uv 随机输入校验最大相对误差低于 1e-12。两条计算路径在 17,472 个分侧谱、层展开和双侧投影数值上的最大绝对差低于 4e-15，见[交叉检查](results/capacity/crosscheck.csv)。
- 先在各次训练内汇总，再报告四种子均值 ± 样本标准差，分母为 3。统计组数和任务位置均不扩大独立训练次数。文中并列数字按 010、012 顺序。表内能量和相对误差以百分数表示，差异用百分点。分组表的维度是每个种子取最小整数后再平均的结果。
- 历史 010 的 PSM-old 有 86.65%–87.51% 的测试窗与实际训练窗共享连续 80 步。保留其权重诊断，独立泛化的讨论更应参考 012。两批第三项任务不同，训练轨迹和验证选模也不同，批次差异不能单独归因于换数据。
""")
hist=pd.DataFrame(summary['historical_archives'])
rows=[]
for b in batches:
    for method,params in [('LoRA1',427776),('TR4',452928),('LoRA16',6510336)]:
        z=hist[(hist.batch==b)&(hist.method==method)].set_index('metric')
        rows.append([b,method,f'{params:,}']+[f'{z.loc[k,"mean"]*scale:.3f} ± {z.loc[k,"sample_sd"]*scale:.3f}' for k,scale in [('rmse',1),('mae',1),('cwru_f1',100),('third_f1',100)]])
put(grid(['历史批次','方法','参数量','RMSE ↓','MAE ↓','CWRU F1 %','第三任务 F1 %'],rows))
put("""TR4 相对 LoRA1 的 RMSE 分别低 0.701 和 0.431，配对改善 4/4、3/4。012 的 TEP F1 低 0.027 个百分点，配对 2 胜 2 负。LoRA1 在分类上已经接近 LoRA16，在回归上仍相差约 1 个 RMSE，不能概括为各任务均接近。没有截断或私有分支消融后的测试结果。

## 二、单层究竟需要多少方向

把 PEFT 保存的权重转成输入在左的形式，ΔW = (α/r) AᵀBᵀ，LoRA1 和 LoRA16 实际缩放均为 2。对 Aᵀ 和 B 分别做薄 QR，再对两个小三角因子的乘积做 FP64 SVD。该表示可完整恢复每个矩阵。按 pᵢ = σᵢ² / Σσⱼ² 定义能量。稳定秩为 1/p₁，能量熵有效秩为 exp(−Σpᵢ log pᵢ)。R95 是使累计能量达到 95% 的最小秩。各位置独立截断的相对误差等于 √(1−E)，总误差先累加所有位置的残差平方与权重平方，再相除开方。先平均误差与先平均能量再开方一般不同。""")
rows=[]
for b in batches:
    for _,x in single[single.batch==b].iterrows():
        rows.append([b,x.method,x.task,ms(x,'e1'),ms(x,'e4'),ms(x,'r95',1),ms(x,'r99',1),ms(x,'stable_rank',1),ms(x,'effective_rank',1)])
put(grid(['批次','方法','任务','E1 %','E4 %','R95','R99','稳定秩','有效秩'],rows))
put('**LoRA16 分位置独立截断**。能量和位置误差为位置等权，整体误差按范数拼接。')
rows=[]
for b in batches:
    z=pd.read_csv(D/'results'/b/'tr_weights'/'truncation_summary.csv')
    for k in (1,2,4,8,12,16):
        x=row(z,method='LoRA16',level='all',k=k)
        rows.append([b,k]+[f'{100*x[c+"_mean"]:.3f} ± {100*x[c+"_sd"]:.3f}' for c in ['energy_kept','ew_energy_kept','rel_error','joint_rel_error']])
put(grid(['批次','保留秩','平均能量 %','总体能量 %','平均位置误差 %','整体误差 %'],rows))
put("""010 四种子 E1 在 84.73%–86.23%，012 在 85.57%–87.55%。E4 分别在 98.99%–99.24%、98.94%–99.15%，原结论稳定。平均值掩盖了明显异质性。仅约 35% 和 39% 的位置单方向达到 95%。Encoder-Q 的 E1 只有 59.47%、62.99%，E4 约 92.9%，R95 约 4.94、4.88。它占原始更新能量约 0.95%，若只看总误差很容易忽略。FFN-wi 单层能量更集中，跨层需求却不低。

全部投影、Attention/FFN、编码与解码、逐层深度和位置详见[单层分报告](TR_WEIGHTS.md)与[010](results/010/tr_weights/spectra_summary.csv)、[012](results/012/tr_weights/spectra_summary.csv) 明细。""")
put(fig('tr_weights/01_single_matrix_energy','单层能量曲线'))
put(fig('tr_weights/06_effective_rank','单位置有效秩分布'))
put("""
## 三、重点结果 · 跨层方向能否共享

按 adapter_groups.json 对齐每个位置。Encoder、Decoder 自注意力及 Decoder 交叉注意力各有 Q/K/V/O 四组，每组 12 层。FFN-wi 和 FFN-wo 各串联 24 层。横向拼接求输入公共基，纵向拼接求输出公共基。QR 后仅需对各位置左或右奇异向量乘奇异值的小块拼接矩阵做 SVD。原始口径 raw 由权重能量决定位置影响，unit 在求基之前对各矩阵按 Frobenius 范数归一化，给所有位置等权。

以下双侧投影为 P Pᵀ ΔW Q Qᵀ，P、Q 分别由两个联合谱取得。两侧各自达到 95% 仍可能在同时投影时低于 95%。投影保留比例只对该组基成立，两个单侧最优子空间的组合未必是双侧最优解。各方法均在自身权重上重新求基。没有拿一套 TR 参数直接拟合 LoRA。
""")
put(fig('capacity/r95_raw','原始能量下各组输入和输出 R95'))
put('[逐矩阵归一化热图](figures/capacity/r95_unit.png) · [四种子全表及 16 维达标计数](DIMENSIONS.md) · [逐组逐种子展开谱](results/capacity/mode_seed.csv)')
put("""### 3.1　LoRA1 已经给出的反例

单个 LoRA1 位置秩必为 1。12 个位置共享时，每侧最多需要 12 个方向，所以 k=12 足以无损表示全部 12 层注意力组的两侧空间。两批 LoRA1 的 Encoder-Q 输入和输出 R95 分别为 11.00/11.50、11.00/11.00，接近每层一条不同方向。合并 FFN 后有 24 层，wi 输出 R95 为 19.25、19.50，wo 输入为 19.75、19.50。k=16 剩余误差全部集中在这两组。

对 LoRA16，按原始权重，16 维两侧各自达到 95% 的组×种子仅 21/56、24/56，双侧实际达到 95% 仅 20/56、23/56。归一化后分别为 17/56、20/56 和 13/56、19/56。LoRA1 两种口径都为 48/56，其余 8 个均为 FFN。计数仅描述覆盖度。
""")
rows=[]
sim=get('similarity_macro_summary')
for b in batches:
    for method in ('LoRA16','LoRA1'):
        z=sim[(sim.batch==b)&(sim.method==method)]
        t=row(z,relation='all')
        rows.append([b,method,ms(t,'input_abs',1,3),ms(t,'output_abs',1,3),ms(t,'rank1_abs',1,4),
                     *[ms(row(z,relation=r),'rank1_abs',1,4) for r in ('adjacent','nonadjacent_same_family','cross_family')]])
put(grid(['批次','方法','输入绝对余弦','输出绝对余弦','秩一矩阵','同栈相邻','同栈非相邻','FFN 跨栈'],rows))
put("""每组取符合条件的层对均值，再对有相应层对的组等权平均。秩一矩阵绝对余弦是两侧绝对余弦的乘积，能排除 SVD 符号翻转。LoRA16 每批仅 1 个位置前两奇异值间距不超过第一奇异值的 5%。完整报告补充子空间重叠 tr(PᵢPⱼ)/k、相邻与非相邻、同栈与跨栈、分投影和深度热图。LoRA1 没有可辨识的高阶单层方向。低余弦说明这些更新不共线，尚不足以证明统计独立或深度间不可共享。""")
put(fig('joint/fig5_012_lora1_ffn_cross_input_abs','012 LoRA1 分组输入方向'))
put(fig('joint/fig5_012_lora1_ffn_cross_output_abs','012 LoRA1 分组输出方向'))
put('### 3.2　两个 LoRA 目标的双侧保留率')
for b in batches:
    rows=[]
    for k in [4,8,9,12,16,24,32,48,64]:
        rows.append([k]+[ms(row(width,batch=b,strategy='ffn_cross',k=k,basis=basis,method=method),'dual_energy')
                           for method in ['LoRA16','LoRA1'] for basis in ['raw','unit']])
    put(grid([b+' · 每侧维度','LoRA16 原始 %','LoRA16 等权 %','LoRA1 原始 %','LoRA1 等权 %'],rows))
put("""从 16 维降至 12 维，LoRA16 原始能量保留率降低 12.76 和 13.36 个百分点，LoRA1 降低约 9–10 个百分点。降至 8 维的损失更大。原始/等权结论方向一致，但不同模块受少数大范数层影响不同。010 的 FFN-wi 用 16 维可保留原始能量 79.97%，逐层归一化后只保留约 56.4%。总量不能替代逐层诊断。

在两个批次的 LoRA16 中，Encoder-Q 是方向维度需求最大的组。相同 k=16 的双侧原始能量分别只有 68.24%、71.92%。Decoder-K 为 97.86%、98.59%，Cross-V 为 95.90%、95.94%。因此更适合在后两者先收缩宽度，保留 Encoder-Q 的选择空间。Cross-V 输入方向较集中，但输出侧仍需约 15 维，收缩时可区分输入和输出侧。高 R95 与大范数并不等价。
""")
put('### 3.3　共享策略与公平比较')
rows=[]
for strategy,ng in [('separate',16),('ffn_cross',14),('self_attn_cross',10),('attn_cross',6)]:
    rows.append([strategy,ng]+[ms(row(width,batch=b,strategy=strategy,k=16,basis=mode,method='LoRA16'),'dual_error') for b in batches for mode in ['raw','unit']])
put(grid(['策略','组数','010 原始误差 %','010 等权误差 %','012 原始误差 %','012 等权误差 %'],rows))
put("""相同宽度下，拆开 FFN 减少误差，合并 Encoder/Decoder 自注意力进一步扩大误差，跨注意力类型全合并风险最高。各组基参数量不同，这个比较不能单独决定用哪种结构。尤其 FFN，若限制为分开各 8 维，合并给 16 维，两者的输入输出核参数相同，此时合并更有利。第六节进一步统一预算与层核容量。
""")
put(fig('joint/fig4_012_reconstruction','012 四种策略的投影误差'))
put("""
## 四、五种环秩与现有 TR 的实际空间

令层核大小为 r×r，闭合输入核与输出核的环边为 m。TR(r,r,m) 有两类上限。每个输入或输出公共基至多 r m 维，每个位置由 r² 个系数决定。将各位置更新向量化成行后，层展开矩阵也至多秩 r²。这一限制同样适用于把所有任务的位置合在一起。当前 TR4 的 4×4 层核对 24 层 FFN 无法独立指定 24 组任意更新。

逐组对输入、输出、层三种展开分别求最优截断能量，取三者最小值，再按组质量汇总，得到这类约束下保留率的**数学上界**。另以双侧投影后的每层小矩阵为行，堆叠后保留前 r² 个奇异方向，得到**固定两侧基再限层秩**的对照。它在选定两侧基下最优，但没有约束核心一定是 Gᵀ ⊗ Iₘ，既非真实 TR 拟合，也不保证是真实 TR 最优值的上界或下界。层模态 Gram 由低秩因子两两内积精确构造，保留符号。三项都在原始能量口径下报告。
""")
rows=[]
for b in batches:
    for k in (16,12,8,9,4):
        def entry(method):
            return row(cand,batch=b,method=method,basis='raw',subset='all',k=k)
        x=entry('LoRA16')
        rows.append([b,x.candidate.replace('-',','),f'{int(x.trainable):,}',f'{k} / {x.layer_cap}',ms(x,'dual_energy'),ms(x,'fixed_three'),ms(x,'upper_bound'),ms(entry('LoRA1'),'dual_energy'),ms(entry('TR4'),'dual_energy')])
put(grid(['批次','环秩','参数','两侧 / 层上限','L16 双侧 %','L16 再限层 %','L16 上界 %','L1 双侧 %','TR4 自身双侧 %'],rows))
put("""每个候选的总参数为 22,272 + 26,112 r m + 192(4r²+3)，沿用 14 组、共享及三个私有层核与三个门控。非均匀环秩是结构估算，未改代码实现或训练。最后一列在三任务实际 TR4 更新上各自拟合公共基，只描述其可压缩性。

- **4,4,4** 的 16 维可完整覆盖现有 TR 更新。若目标是复现 LoRA16，三种展开的几何上界也仅为 85.84% 和 87.78%。仅优化双侧基无法突破这一上界。任务训练可以找到其他有效解。
- **4,4,3** 保留 16 维层展开上限，12 维双侧保留现有 TR4 的 99.44% 和 99.60%。适合作压缩对照。以复现 LoRA16 为目标时，现有 14 组上能量下降明显。
- **4,4,2** 保留现有 TR4 约 97% 的能量，作为节省预算再分配的基线有意义。两侧同时压到 8 维会显著损失独立 LoRA 方向。
- **3,3,3** 的两侧有 9 维，但层展开也只有 9 维。不能仅凭 9 大于 8 判断优于 4,4,2。等权 LoRA16 在 010 的两侧保留 52.52%，加入层上限后变为 47.73%。
- **2,2,2** 同时把两类上限压到 4。即便重构原 TR4 自身，双侧也只保留约 84%–85%，适合设为压缩下限。
""")
put(fig('capacity/own_geometry','各自权重的共享宽度需求'))
put("""合并三个任务后，按组等权平均，实际 TR4 在原始权重下的输入/输出 R95 为 4.63/5.02 与 4.54/4.98，归一化后约 5.5。实际使用的高能方向少于 16。一个可能原因是学习目标足够集中，另一个可能原因是共享和优化使权重适应了受限结构。现有检查点不能区分这两种解释。

[候选表](results/capacity/candidate_summary.csv) · [逐组、逐种子候选](results/capacity/group_seed.csv) · [四策略 4–64 维双侧与层约束曲线](results/capacity/wide_summary.csv) · [按任务的三种展开](results/capacity/mode_summary.csv)
""")
put("""
## 五、Shared-Private 是否形成了任务特异性

对位置 l 和任务 t，层核为 Gₗ + sigmoid(gₗₜ) Dₗₜ。按归档的索引展开输入核 U、输出核 V，最终更新为 U [(Gₗ + sigmoid(gₗₜ) Dₗₜ)ᵀ ⊗ I₄] V，归档缩放是 1。共享更新 S 与门控后的私有更新 P 在同一权重空间满足 ΔW = S + P。逐任务分析保留了原始私有核、门控后核、共享和完整更新四类量。

- **没有全局数值秩塌缩。** 4,608 个 TR4 最终矩阵的数值秩全部为 16。输入和输出核展开也均达到 16。共享层核有效秩为 1.93、1.93，任务层核为 1.88、1.87，输入展开为 9.34、9.07，输出展开为 6.29、6.20。中间 Kronecker 乘积会重复层核奇异值，外侧两个非正交因子又会改变谱。最终有效秩约 2.36，超过 LoRA16 的 1.70 和 1.68，但远低于 16。满秩与能量集中可以并存。
- **任务确有差异。** 下表顺序为 CWRU/C-MAPSS、CWRU/第三任务、C-MAPSS/第三任务。同位置完整更新的余弦普遍较高，私有部分的方向差异更大。010 分类任务更相似，012 缺乏一致的分类与回归分界。
""")
rows=[]
for b in batches:
    p=pd.read_csv(D/'results'/b/'tr_weights'/'pairs.csv')
    for label,t in p.groupby('pair',sort=False):
        z=t.groupby('seed')[['weight_cos','weight_private_cos']].mean()
        rows.append([b,label]+[f'{z[c].mean():.3f} ± {z[c].std():.3f}' for c in z])
put(grid(['批次','任务对','完整余弦','门控私有余弦'],rows))
put(fig('tr_weights/07_task_cosines','完整和私有方向的比较'))
put("""**范数和门控应分开解释。** 010 各任务平均门控在 0.519–0.530，012 在 0.523–0.529。按 CWRU、C-MAPSS、第三任务顺序，平均 ‖P‖/‖S+P‖ 为 0.234、0.269、0.209 和 0.291、0.301、0.266。共享与私有更新的余弦分别为 0.462、0.434、0.480 和 0.293、0.424、0.517。总体同向，局部可抵消。012 的 CWRU 有约 31% 的位置共享与私有内积为负，约 26% 的位置加入私有项后总范数变小。因存在交叉项，范数比不能解释成可加的能量或性能贡献。

**一个确定的零信号来源。** 每个 TR4 检查点的 C-MAPSS 解码自注意力 Q/K 共 24 个位置私有核为零，门控 logit 为零。这一路径只有一个解码起始位置，单键 softmax 恒为 1。门控 0.5 对应初始化，不能作为任务偏好。每批 96 个零私有核及其门控后副本在计算方向时按未定义处理。三任务的完整权重均非零。

**最值得分开看的是 FFN 的两个投影。** wo 在 010、012 的任务对有符号余弦均值为 0.714、0.465，私有范数比约 0.531、0.670。012 约 24% 的任务对位置方向相反，绝对余弦均值 0.763，方向翻转解释了一部分差异。wo 的更新能量份额仅 4.65%、4.10%，但在同位置任务对差平方中的份额为 21.79%、25.39%。012 编码器 wo 的任务余弦约 0.323，低于解码器 wo 的 0.608。wi 的余弦高达 0.975、0.964，但更新幅度大，差平方仍占 25.23%、19.91%。平均余弦不能替代幅度统计。由此值得分别检查 wo 的方向自由度和 wi 的任务幅值调制。
""")
put(fig('tr_weights/08_gate_private_by_depth','分任务门控与私有更新的深度分布'))
put("""
## 六、最值得做的等预算对照

### 6.1　固定注意力，改变 FFN 的分组和宽度

保持所有注意力为 TR(4,4,3)，共享宽度 12。两种 FFN 方案的输入输出核参数完全相同，层核、门控与时序投影参数也相同。每个方案共 **425,280** 个可训练参数，较 LoRA1 少 2,496 个，较原 TR4 少 27,648 个。

| 位置 | 拆分方案 · separate | 合并对照 · ffn_cross |
|---|---|---|
| 三种注意力的全部 Q/K/V/O | 各组 12 维 | 各组 12 维 |
| FFN-wi | 编码器和解码器各 12 维 | 两栈合用 24 维 |
| FFN-wo | 编码器 12 维，解码器 8 维 | 两栈合用 20 维 |
| 对应环秩 | 15 组 (4,4,3)，解码器 wo 为 (4,4,2) | 注意力 (4,4,3)，wi (4,4,6)，wo (4,4,5) |

当只比较两侧基时，两种方案的表现接近。再限制层展开秩不超过 16，一个 24 层组必须压缩层间差异，而每个独立的 12 层组没有这一额外截断。下表的差值为拆分减合并，使用同种子配对。
""")
rows=[]
for b in batches:
    for method in ['LoRA16','LoRA1']:
        for basis in ['raw','unit']:
            x=row(matched,batch=b,method=method,basis=basis,subset='all',design='matched')
            rows.append([b,method,basis,ms(x,'separate_fixed_layer16'),ms(x,'ffn_cross_dual_energy'),ms(x,'ffn_cross_fixed_layer16'),ms(x,'diff_fixed_layer16'),f'{round(4*x.wins_fixed_layer16_mean)}/4'])
put(grid(['批次','几何目标','口径','拆分再限层 %','合并仅双侧 %','合并再限层 %','差值 pp','拆分更高'],rows))
put("""**这项比较对预算敏感。** 两个方案都再限层秩时，若把 FFN 改成拆开各 8 维和合并 16 维，总量 379,200，LoRA16 的原始几何保留率反而以合并更好。若各自拆分给 12 维、合并 24 维，总量 440,640，拆分占优。这个现象符合两种约束的不同作用。在很窄的空间里，合并可集中分配输入输出方向。在空间加宽后，24 层仍由 16 个层系数方向描述。即使每侧宽度增至 64，LoRA16 只考虑双侧时保留约 99.8%，再限层秩后只有约 91.3%、92.0%。

这里的对照仍是放松了张量环核心约束的数学实验。拆分方案没有层展开截断，也依然需要满足真实 TR 核的耦合形式。它的较高几何得分不能保证实际可以训练到该值，也不能直接证明拆分有性能优势。本对照同时改变 FFN 的组数和组内宽度，若要区分两者的作用，还需固定宽度的结构对照并报告额外参数。
""")
put(fig('capacity/layer_cost','层展开限制和参数预算'))
put("""
### 6.2　方案的稳健性检查

在参数上限 427,776 下，固定层核大小为 4×4。各批、各 LoRA 目标、各分组策略独立执行四折留一种子。每次仅依据其他三个种子的几何得分做离散预算分配，留下的种子重新计算自身的最优单侧基，检验宽度分配。没有跨种子迁移基向量，也没有训练模型。这检验的是宽度选择的可重复性，四折相互共享选择数据。为兼顾大范数位置和一般位置，我把 raw 和 unit 下的再限层保留率各赋一半权重。这是本次分析的探索性选择，未用测试指标选配置。

初始候选宽度为 8、12、16、24、32，扩展为 4 到 32 的所有 4 的倍数。对 separate，两种搜索范围、两批、两种 LoRA 和四折均选出了上面同一结构。下表为扩展搜索的几何均分，四个策略分别优化宽度。""")
rows=[]
for method in ['LoRA16','LoRA1']:
    for b in batches:
        rows.append([b,method]+[ms(row(selection,batch=b,method=method,criterion='expanded',strategy=st),'balanced') for st in ['separate','ffn_cross','self_attn_cross','attn_cross']])
put(grid(['批次','目标','separate %','ffn_cross %','self_attn_cross %','attn_cross %'],rows))
put("""仅用原始能量、仅看双侧投影时部分合并方案可反超，见[联合报告的预算比较](JOINT.md)。前述平衡目标额外照顾了小范数位置和层展开限制，不能把选择准则当作真实任务的效用函数。最稳定的是“需要控制层间独立性”这一研究动机，最优配置还需训练检验。

### 6.3　层级独立残差的机会和代价

在 14 组统一 (4,4,2) 的双侧投影后，给 48 个 FFN 位置的**剩余误差**分别补一个最佳秩一方向。残差谱用拼接低秩因子的 QR 精确计算。预算估算为 244,032 + 48 × 3,840 = 428,352，保留原本门控，比 LoRA1 多 576。若另行固定全部 576 个标量门控，可对齐至 427,776，但会增加一个干预因素。LoRA16 原始能量保留 84.87%、86.06%，接近原 TR4 宽度的双侧几何值。逐位置等权仅保留 60.98%、62.02%，明显低于原来约 82%。说明重点补 FFN 可以恢复大范数层，但压缩其他位置的代价很明显。该计算以理想的双侧投影为起点，未强制 TR 核耦合，也未模拟门控学习，因此仅支持把混合残差方案列为备选。

[参数相同的对照](results/capacity/equal_cost_summary.csv) · [留一种子明细](results/capacity/selection_seed.csv) · [各组选中宽度](results/capacity/selected_widths.csv) · [额外结构对照](results/capacity/design_summary.csv)
""")
put("""
## 七、四项研究假设的证据

| 假设 | 支持证据 | 相反证据或替代解释 | 局限与下一步 |
|---|---|---|---|
| H1 单层需求低，TR4 高秩冗余 | LoRA16 有效秩 1.70、1.68，前四方向约 99%。TR4 现有解每侧 12 维保留超过 99% | Encoder-Q 单层 R95 接近 5。TR4 最终更新全部满秩，有效秩更高。LoRA1 的历史 RMSE 仍落后 LoRA16 | **低有效秩证据强，训练冗余证据有限**。权重没有包含输入激活协方差及训练路径。值得做 4,4,3 的压缩对照，不宜直接全局降到 2 |
| H2 跨层共享可能成为瓶颈 | 单层独立秩 4 总误差约 5%，跨层 16 维仍约 37%–40%。LoRA1 的 FFN 也超过 16 维。合并 24 层受层展开限制 | 相邻层方向更相似。窄预算时合并 FFN 更有利。TR4 自己的 8 维几何保留率仍接近 97% | **方向异质性证据强，性能因果证据不足**。LoRA 解有多种等效表示，TR 无需复刻它。优先比较 425,280 参数的拆分与合并 |
| H3 模块适合不同容量 | Encoder-Q 输入和输出 R95 约 45–51，Decoder-K 约 12–13，FFN 两侧不对称。预算搜索跨种子稳定 | 统一 rank=4 的多数组实际高能维度不大。Encoder-Q 虽难重构却占不到 1% 的 LoRA16 能量。留一搜索仍把大多数拆分组定为 12 维 | **模块差异证据强，值得优先验证少量例外**。实际指标权重未知。保持任务私有层核，先分组再做宽度对照 |
| H4 共享输入、输出核限制任务方向 | 三任务都被限制在相同的两侧基和层映射中。012 的 FFN-wo 私有比约 0.67，任务间有显著方向差异，编码器更突出 | 现有共享基已经允许私有更新改变方向，甚至反向。实际联合 R95 远低于 16，观察不到整体饱和。完整更新余弦多在 0.87 以上 | **结构限制确定，已妨碍性能的证据弱**。没有独立任务最优权重作为反事实。可仅在编码器 wo 比较私有输出方向和同预算共享方向，不能据此断言负迁移 |

本次不能回答截断到 Rank4 是否保持 F1 或 RMSE、高秩训练再截断是否优于原生低秩训练、任务门控对预测的净贡献、优化与结构约束各自的因果份额。当前数据只说明权重几何。若后续开展训练，应预先固定预算、验证选模与三项任务评价方式，四种子配对，分别报告各任务的方向及离散程度。优先依据 012 的数据协议复核，并保留原始 LoRA1、LoRA16 和 TR4 锚点。

## 八、交付与复现

在原 TR 项目根目录运行下列命令。脚本固定隐藏 CUDA 设备，限制数学库为单线程，串行低优先级执行。需保留原项目虚拟环境、原有两批归档、冻结运行时及本地 T5 文件。原始训练与数据目录仅供读取。若已有匹配的摘要，优先复用已验证的适配器和联合谱明细。报告中的解释针对本次固定的 24 份检查点。

~~~bash
cd /home/xqf/projects/TR
bash analysis/010_012_weight_diagnostics/run_all.sh
~~~

| 交付内容 | 文件或目录 |
|---|---|
| 范围、归档索引、复现入口 | [范围](configs/SCOPE.md) · [清单](configs/inventory.json) · [脚本](scripts/) · [运行入口](run_all.sh) · [日志](logs/) |
| 批次数据与适配位置 | [010](results/010/) · [012](results/012/)，各批的 tr_weights 含 spectra、truncation、cores、factors、contribution、pairs 和 validation |
| 联合谱、跨层方向、逐位置误差 | 各批 joint 对应 LoRA16，joint_lora1 对应 LoRA1。seed 子目录保留 membership、spectra、pairs、projection_sites 等。20、28、48、64 维双侧位置补表见 [wide_positions](results/capacity/wide_positions.csv) |
| 汇总、候选、检验 | [JSON](summary.json) · [14 组表](DIMENSIONS.md) · [跨模型 CSV 目录](results/capacity/) · [验收记录](verification.json) |
| PNG 与矢量 PDF | [单层及任务](figures/tr_weights/) · [跨层投影](figures/joint/) · [容量与预算](figures/capacity/) |

## 九、建议研究优先级

1. **不同模块采用不同秩和共享策略。** 先比较 425,280 参数的两种方案。把解码器 FFN-wo 压至 8 维时保留任务私有层核，并关注其任务差异。该方向在双批、双 LoRA 参考目标上都有稳定的几何动机。
2. **针对性减弱跨层共享。** 首先拆开编码器和解码器的 FFN，再评估是否需要分开深浅层。保留注意力原分组。小预算下合并有优势，拆分应作为受控变量。
3. **非均匀张量环秩。** 优先保留 4×4 层核，把第三边调至 3，并以 4,4,2 和 3,3,3 区分两侧宽度与层系数容量。
4. **其他方向，直接增加层展开的自由度。** 若坚持 24 层共用 FFN 输入输出基，比较分栈核心映射或额外共享基组合。仅加宽两侧无法突破 16 维层展开上限。需与拆分方案匹配预算。
5. **共享 TR 加层级独立低秩残差。** 几何上能补回一部分 FFN 损失，等权保留率偏低。先限于少量位置，把加残差和降低主干宽度分开验证。
6. **改进任务私有参数。** 只在 Encoder FFN-wo 试验小规模私有方向，并配同参数共享对照。wi 先考虑幅度调制。暂无依据把全部输入输出核私有化。
7. **降低统一 TR rank。** 适合作参数效率基线。统一降低会同时削弱不同模态，难以解释收益和损失来自哪一侧。
8. **全面强化共享。** 目前支持度最低。相同宽度下合并注意力显著增大误差。在极小预算或仅局部模块上仍值得保留这一对照。
""")
(D/'DIAGNOSTIC_REPORT.md').write_text('\n\n'.join(blocks)+'\n')
print('Wrote',len(blocks),'report blocks')
