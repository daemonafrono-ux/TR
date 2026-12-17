#!/usr/bin/env python3
"""Build the phase-one chapter from the archived weight tables."""
from tr_weights_report import D, FIG, KS, BATCHES, GROUPS, LABELS, TASKS, SEEDS, MODULES, load, pd
from functools import lru_cache
import re

chunks=[]
def put(text):
    chunks.append(text.strip())


def grid(columns,rows):
    body=['| '+' | '.join(str(v) for v in row)+' |' for row in rows]
    put('| '+' | '.join(columns)+' |\n|'+'|'.join(['---']*len(columns))+'|\n'+'\n'.join(body))


def figure(stem,alt):
    assert all((FIG/(stem+'.'+ext)).exists() for ext in ('pdf','png'))
    put(f'![{alt}](figures/tr_weights/{stem}.png)\n\n[打开矢量 PDF](figures/tr_weights/{stem}.pdf)')


@lru_cache(None)
def raw_summary(b,table):
    return load(b,table+"_summary")


def summary(b,table,level="all"):
    df=raw_summary(b,table)
    return df if 'level' not in df else df[df.level==level]


def stat(row,key,scale=1,digits=3):
    mean,sd=row[key+"_mean"],row[key+"_sd"]
    if pd.isna(mean):
        return "—"
    return f"{mean*scale:.{digits}f} ± {sd*scale:.{digits}f}"


def pct(row,key,digits=2):
    return stat(row,key,100,digits)


def ordered(b):
    data=summary(b,"spectra")
    for m,t in [("LoRA1","all"),("LoRA16","all")]+[("TR4",v) for v in TASKS[b]]:
        z=data[(data.method==m)&(data.task==t)]
        assert len(z)==1
        yield b,m,LABELS.get(t,"三任务共享"),z.iloc[0]


def main():
    put(r"""# 单层截断、TR4 有效秩与任务差异

本章限于 010 A 和 012 A 原始 100 轮实验，由各次训练的验证集最佳检查点计算。全部数值是权重统计或局部适配器校验。未启动训练、整模型推理或性能消融。第一阶段范围见 [SCOPE.md](configs/SCOPE.md)。

**最值得区分的是三个问题。** 单层更新需要几条奇异方向，层与层之间能否共用这几条方向，同一位置的三个任务是否需要不同更新。这里回答第一和第三个问题。第二个问题需要跨层联合分解，单层秩不能代替联合秩。

- **LoRA16 的单层能量高度集中。** 前四个方向的等权能量约为 99.1%，但编码器自注意力 Q 在截断到 4 后仍有约四分之一的相对 Frobenius 误差。
- **TR4 的谱更分散。** 其数值秩均为 16，能量熵有效秩约 2.36，95% 能量约需 3 个方向，99% 能量约需 5 个。LoRA16 的有效秩约 1.7。
- **任务差异和高秩需求落在不同位置。** TR4 的 FFN 输出投影 wo 有效秩最低，任务之间的有符号余弦也最低。只依据有效秩给它削减私有容量会忽略任务差异。
- **私有残差看得见，门控的独立效果仍未知。** 平均 gate 在 0.519 至 0.530 附近。实际私有权重与完整更新的范数比在各任务平均约 0.21 至 0.30，局部存在抵消。权重几何无法给出预测性能贡献。

## 1. 取数与核验

每批只读归档根目录 summary.json 所列的 A__lora1、A__lora16 和 A__shared_private_grouped_uv。逐次检查 config.json、最佳检查点索引、100 条验证日志最低 selection_score、原测试记录引用的检查点、归档 runtime 和依赖版本、T5-base 指纹、适配器报告与参数名。每批独立进程导入对应 runtime。模型映射到 CPU，使用 eval 和 inference_mode，禁用 CUDA。局部数值校验只向适配器分支输入固定随机向量。

010 使用 CWRU-v2、C-MAPSS-v2、PSM-old。012 使用 CWRU-v2、C-MAPSS-v2、TEP。主干原生 lm_head 冻结，输出模式为 numeric_expectation。下表列出验证集选中的 epoch。完整路径及 SHA-256 见 [010 清单](results/010/tr_weights/checkpoints.csv) 和 [012 清单](results/012/tr_weights/checkpoints.csv)。""")
    rows=[]
    for b in BATCHES:
        c=load(b,"checkpoints")
        for m in ["LoRA1","LoRA16","TR4"]:
            z=c[c.method==m].set_index('seed').loc[SEEDS]
            assert z.trainable.nunique()==z.scale.nunique()==1
            rows.append([b,m,f"{z.trainable.iloc[0]:,}",int(z.scale.iloc[0]),*z.epoch.tolist()])
    grid(["批次","方法","可训练参数","缩放",*[f"种子 {s}" for s in SEEDS]],rows)
    put(r"""每个模型均有 192 个位置。每个编码器块有自注意力 Q/K/V/O 和 FFN wi/wo 共 6 处，每个解码器块额外有跨注意力 Q/K/V/O 共 10 处，两个栈各 12 个块。按 ffn_cross 组织为 12 个注意力组各 12 处，另有 wi、wo 两个跨栈组各 24 处。LoRA 的单位置更新对三个任务相同，只计一次。TR4 每个位置分别计算三个任务。

**统计单位为一次训练。** 先在每个种子内部按位置、任务或分组汇总，再对 4 个种子求均值和样本标准差，分母为 3。表内 ± 均采用这一口径。单位置图中的 192 个点描述层间分布。除单列能量权重或拼接统计外，默认每个位置等权。数值按显示精度四舍五入，完整精度见 CSV。

### 1.1 重构公式

用行向量输入，统一采用输入维 × 输出维。LoRA 的 PEFT 参数为 $A\in\mathbb R^{r\times d_{in}}$、$B\in\mathbb R^{d_{out}\times r}$，实际存储方向的增量为 $sBA$。核验 fan_in_fan_out 关闭、未合并且 $s=\alpha/r=2$。分析矩阵为其转置 $\Delta W=sA^\top B^\top$。对 $A^\top$ 和 $B$ 分别做薄 QR，仅需分解 $sR_A R_B^\top$。截断沿用训练时缩放，不重新归一化。

TR4 的 SharedPrivateLayerRouter 给出位置 $l$ 与任务 $t$ 的共享核 $S_l$、私有参数 $D_{lt}$ 和门控 $g_{lt}=\operatorname{sigmoid}(z_{lt})$。有效核为 $G_{lt}=S_l+g_{lt}D_{lt}$。设 $U_{i,(b,c)}=G_{in}[b,i,c]$，$V_{(a,c),o}=G_{out}[c,o,a]$，与运行时 input_factor 和 output_factor 逐元素核对。实际 tr_scale 为 1。

$$
\Delta W_{lt}[i,o]=s\sum_{a,b,c}G_{lt}[a,b]G_{in}[b,i,c]G_{out}[c,o,a],
\qquad
\Delta W_{lt}=sU(G_{lt}^{\mathsf T}\otimes I_4)V .
$$

令 $U=Q_U R_U$，$V^\top=Q_V R_V$，则 $\Delta W=Q_U Z Q_V^\top$，其中 $Z=sR_U(G^\top\otimes I_4)R_V^\top$ 为 16 × 16 矩阵。左右正交列保持非零奇异值、范数以及相同位置各任务之间的内积。因此可以在 $Z$ 上精确计算这些量，避免对上千维的矩阵做稠密 SVD。共享与门控私有两部分分别使用 $S$ 和 $gD$ 代入同一线性映射。每个位置核验两部分之和与有效更新相等。

### 1.2 数值误差

每个位置和任务使用 3 条随机输入验证 TR 的 grouped_uv。每个 LoRA 位置都核验完整秩 SVD 重构及局部分支输出。每组首位置另做稠密核验，TR 使用直接三核收缩，LoRA 使用 PEFT 的 get_delta_weight。表内为全部位置和种子的相对误差最大值，分母为参照向量或矩阵范数，下限 $10^{-12}$。""")
    rows=[]
    for b in BATCHES:
        v=load(b,"validation")
        for m in ["LoRA1","LoRA16","TR4"]:
            q=v[v.method==m]
            k1,k2,k3,k4=(['fp32_forward','fp64_forward','fp64_core','fp64_dense'] if m=='TR4'
                         else ['fp32_lora_branch','fp64_lora_branch','full_svd','peft'])
            def err(key):
                return f"{q[key+'_rel_error'].max():.3g}"
            rows.append([b,m,len(q),err(k1),err(k2),err(k3),int(q[k4+'_rel_error'].count()),err(k4)])
    grid(["批次","方法","局部核验数","FP32 分支","FP64 分支","完整 SVD 或 TR 核","稠密核验数","稠密误差"],rows)
    put(r"""所有分解、范数和内积用 float64。实际 LoRA 的 rank 16 完整分解有浮点误差，理论截断尾项为零。两者分别列在本表和下节。

奇异值接近零的阈值为 $\max(10^{-12},\epsilon_{64}\max(m,n)\sigma_1)$，另统计不超过该值和 $10^{-6}\sigma_1$ 中较大值的微小奇异值。每批 3,840 个更新矩阵和 112 个共享因子展开矩阵均无零范数，结构上限内无接近零或微小奇异值。每批 7,680 条层核记录中有 192 个零矩阵，共 768 个零奇异值。它们来自 C-MAPSS 的解码器自注意力 Q/K，4 个种子 × 24 个位置，原始私有核和门控后私有核各记一次。共享核及有效核均非零。

回归只输入一个解码起始 token，自注意力每行只含一个可选键，softmax 恒为 1。这与 Q/K 私有核保持为零相符。零范数的能量比例、熵秩和余弦留空，均值排除这些项。每批共享与私有余弦排除 96 处，私有任务对余弦排除 192 处。完整更新仍有定义，私有范数比按零计入。解码器自注意力 Q/K 的高相似度不能外推到长序列生成。

## 2. 单位置有效秩与截断误差

设 $p_j=\sigma_j^2/\sum_i\sigma_i^2$。$E(k)=\sum_{j\le k}p_j$，$R_q$ 为首次达到 $q\%$ 能量的最小整数秩。表中 R90、R95、R99 是先逐位置求整数，再平均得到的小数。

$$
\operatorname{StableRank}(W)=\frac{\|W\|_F^2}{\|W\|_2^2}=\frac1{p_1},
\qquad
\operatorname{EffectiveRank}(W)=\exp\left(-\sum_{j:p_j>0}p_j\log p_j\right).
$$

### 2.1 位置等权的累计能量

下表累计能量均为百分数。所有方法的 E(16) 均为 100%，标准差为零。LoRA1 的可用方向只有一个。""")
    grid(["批次","方法","任务","E(1)","E(2)","E(4)","E(8)","E(12)"],
         [[b,m,t,*[pct(z,f"e{k}",3) for k in [1,2,4,8,12]]] for b in BATCHES for _,m,t,z in ordered(b)])
    grid(["批次","方法","任务","R90","R95","R99","稳定秩","有效秩"],
         [[b,m,t,*[stat(z,k) for k in ["r90","r95","r99","stable_rank","effective_rank"]]]
          for b in BATCHES for _,m,t,z in ordered(b)])
    put("同种子配对比较时，TR4 的有效秩在每个批次、每个任务均高于 LoRA16，均为 4/4 个种子同向。010 各任务均值差为 +0.651 至 +0.674，012 为 +0.675 至 +0.689。各自的参数化和约束不同，秩更高仅表示能量分散在更多方向。")
    figure("06_effective_rank","不同方法的单位置有效秩分布")
    put(r"""### 2.2 按位置能量加权

在每个种子内，用 $w_l=\|\Delta W_l\|_F^2$ 加权。表中 E 为百分数，R95 与有效秩同样按 $w_l$ 加权。大更新会在这里占据更大比重。""")
    grid(["批次","方法","任务","E(1)","E(4)","E(8)","E(12)","加权 R95","加权有效秩"],
         [[b,m,t,*[pct(z,f"ew_e{k}",3) for k in [1,4,8,12]],stat(z,"ew_r95"),stat(z,"ew_effective_rank")]
          for b in BATCHES for _,m,t,z in ordered(b)])
    put(r"""### 2.3 LoRA16 的最佳局部截断

保留每个矩阵前 $k$ 个奇异方向。局部绝对残差 $a_l=(\sum_{j>k}\sigma_{lj}^2)^{1/2}$，局部相对残差 $r_l=a_l/\|\Delta W_l\|_F$。位置平均误差为 $\operatorname{mean}_l r_l$。总误差为 $\sqrt{\sum_l a_l^2/\sum_l w_l}$，也就是 $\sqrt{1-E_{\mathrm{weighted}}(k)}$。二者在每个种子内独立计算后再跨种子平均。下表除 k 外均为百分数。最大位置误差为每颗种子的 192 处最大值再做四种子汇总。""")
    rows=[]
    for b in BATCHES:
        s=summary(b,"truncation")
        for _,z in s[(s.method=="LoRA16")&s.k.isin(KS)].sort_values('k').iterrows():
            rows.append([b,z.k,*[pct(z,key,3) for key in ["energy_kept","ew_energy_kept","rel_error","joint_rel_error","max_rel_error"]]])
    grid(["批次","k","等权能量","加权能量","位置平均误差","总误差","最大位置误差"],rows)
    figure('01_single_matrix_energy','单位置 SVD 能量保留与总体相对误差')
    put("""图中 TR4 曲线先在每颗种子内等权平均三个任务，详细结果逐任务保存。上图显示每个位置的平均保留能量，下图使用总误差。局部截断没有跨层共享限制。原生 LoRA1 的能量完全落在一个方向，这一事实没有给出它与 LoRA16 第一方向的对齐程度。""")
    figure("02_lora16_rank4_error","按原 TR 分组计算的 LoRA16 秩四截断误差")
    put("按各组自身更新能量归一化，编码器自注意力 Q 的局部尾项最大。下表补充分栈、Attention/FFN、Q/K/V/O 和深度分析，E(4) 及误差均为百分数。深度 1–4、5–8、9–12 合并相同块序号的两栈位置，分栈逐块数据见 stack_depth。")
    rows=[]
    for b in BATCHES:
        for lvl,names in [('family',['Attention','FFN']),('stack',['encoder','decoder']),
                          ('projection',list('qkvo')+['wi','wo']),('depth_bin',['1-4','5-8','9-12']),
                          ('group',['encoder__self_attn__q'])]:
            t=summary(b,'truncation',lvl)
            t=t[(t.method=='LoRA16')&(t.k==4)].set_index('stratum')
            for name in names:
                z=t.loc[name]
                rows.append([b,LABELS.get(name,name),int(z.n_sites_mean),pct(z,'energy_kept'),pct(z,'rel_error'),pct(z,'joint_rel_error')])
    grid(["批次","范围","位置数","E(4)","位置平均误差","总误差"],rows)
    put("局部尾项显著的位置值得进一步检查。即使前四个方向保留 99% 能量，输入激活的方差、方向和下游非线性也会影响这些尾项的实际作用。本文没有从权重误差推算预测误差。")
    put(r"""## 3. 层核、共享输入输出因子与最终秩

### 3.1 共享因子与层核

每个种子有 14 个输入因子和 14 个输出因子。这里的因子统计按 14 组等权，每个因子仅计一次。层核按位置等权。表中 E 均为百分数。""")
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,'factors').iterrows():
            rows.append([b,z.factor,*[pct(z,k) for k in ['e1','e4','e8','e12']],
                        *[stat(z,k) for k in ['r95','r99','effective_rank']]])
    grid(["批次","展开因子","E(1)","E(4)","E(8)","E(12)","R95","R99","有效秩"],rows)
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,"cores").iterrows():
            if z.component=='private_raw':
                continue
            kind={"shared":"共享","effective":"有效","private_gated":"门控私有"}[z.component]
            rows.append([b,kind,LABELS.get(z.task,"共享"),int(z.n_valid_mean),pct(z,'e1'),stat(z,'r95'),
                         stat(z,'r99'),stat(z,'effective_rank')])
    grid(["批次","层核","任务","每种子有效数","E(1)","R95","R99","有效秩"],rows)
    put(r"""所有输入及输出因子的数值秩均为 16，所有共享核和任务有效核的数值秩均为 4。门控私有核的非零标量只改变奇异值的绝对尺度，保持相对能量和有效秩不变。

中间矩阵 $G^\top\otimes I_4$ 将 $G$ 的每个奇异值重复四次，因此中间数值秩上限为 $4\operatorname{rank}(G)$。精确秩满足

$$
\operatorname{rank}(\Delta W)\le\min(\operatorname{rank}(U),4\operatorname{rank}(G),\operatorname{rank}(V)).
$$

各层的实际数值秩均为 16。输出因子通常比输入因子更集中。以 wo 为例，输出因子的熵有效秩只有约 1.94 和 1.80，最终更新约 1.19 和 1.17。组内因子虽有 16 个可用方向，能量却高度不均。输入、输出因子和层核的谱还依赖内部基底及缩放，不能把各自的有效秩直接相乘，也不能据此给出唯一的瓶颈归因。

### 3.2 各组的秩与私有更新

每组先对该组位置、再对任务或任务对等权平均，最后求四个种子的均值 ± 样本标准差。表中的三个秩均采用熵有效秩。任务余弦指同位置完整权重更新的有符号余弦，私有比指门控后的私有范数除以完整更新范数。""")
    for b in BATCHES:
        put(f"#### {b}")
        factors=summary(b,"factors","group").set_index(["stratum","factor"])
        s=summary(b,"profile","group").set_index("stratum")
        grid(["组","输入因子秩","输出因子秩","完整更新秩","任务余弦","私有比"],
             [[LABELS[group],*[stat(factors.loc[(group,k)],"effective_rank") for k in ("input","output")],
               *[stat(s.loc[group],k) for k in ("effective_rank","weight_cos","weight_private_ratio")]]
               for group in GROUPS])
    put("""层核有效秩与最终有效秩的相关性为正且有限。下表在每颗种子内分别按 192 个位置或 14 个组算 Pearson 相关系数，再按四颗种子汇总。14 组统计中将最终更新的有效秩先在每组内平均，避免重复计算共享因子。不同投影类型及参数化的尺度都可能造成相关性。""")
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,"correlation").iterrows():
            rows.append([b,LABELS[z.task],*[stat(z,k) for k in ['corr_core_vs_weight_rank_192sites',
                         'corr_input_vs_weight_rank_14groups','corr_output_vs_weight_rank_14groups',
                         'corr_gate_vs_weight_private_ratio','corr_core_vs_weight_private_ratio']]])
    grid(["批次","任务","层核秩与更新秩","输入秩与更新秩","输出秩与更新秩","gate 与私有比","层核与权重私有比"],rows)
    put(r"""## 4. 任务特异性与差异来源

对于相同位置两个任务的更新 $X,Y$，用 $\langle X,Y\rangle_F/(\|X\|_F\|Y\|_F)$ 计算余弦，保留符号。另将所有位置向量化后按相同顺序拼接计算总体余弦。拼接余弦会体现各位置的相对尺度。逐位置能量加权余弦另按 $(\|X\|_F^2+\|Y\|_F^2)/2$ 加权。这三个统计口径分别保存。

下表的核与权重均使用同一组任务。私有比较包含门控。涉及 C-MAPSS 时，私有余弦的逐位置均值只覆盖 168 个有效位置。拼接余弦保留零向量所在块。""")
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,"pairs").iterrows():
            pair=' × '.join(LABELS[v] for v in z.pair.split(' / '))
            rows.append([b,pair,*[stat(z,k) for k in ["core_cos","weight_cos","ew_weight_cos","weight_joint_cos",
                                                       "core_private_cos","weight_private_cos"]]])
    grid(["批次","任务对","有效核","完整权重","加权权重","拼接权重","私有核","私有权重"],rows)
    figure("07_task_cosines","完整与私有权重的任务余弦热力图")
    put("""两个分类任务的完整权重是否更相似，可在同一颗种子内计算分类对余弦减去两个分类与回归配对余弦的均值。下表正值表示分类对更相似。""")
    rows=[]
    for b in BATCHES:
        t=summary(b,"contrasts")
        for _,z in t[(t.contrast=="CC_minus_mean_CR")&t.metric.isin(['weight_cos','weight_joint_cos','weight_private_cos'])].iterrows():
            rows.append([b,{"weight_cos":"完整权重","weight_joint_cos":"拼接权重","weight_private_cos":"私有权重"}[z.metric],
                         stat(z,'delta',digits=4),f"{z.positive}/4",f"{z.negative}/4"])
    grid(["批次","口径","分类对减去分类与回归平均","正值种子","负值种子"],rows)
    put(r"""010 的等权差约 +0.031，四颗种子同向。012 的等权差约 +0.003，小于种子间样本标准差。012 中 CWRU 与 C-MAPSS 的平均余弦还高于 CWRU 与 TEP。拼接计算时两批的分类对均为四颗种子同向。只靠分类与回归的任务属性解释差异，证据仍有限。

### 4.1 差异主要在哪里

余弦只反映方向。再计算每个分组占全部任务对权重差平方的份额，并将其与该组占全部更新能量的份额比较。每颗种子内先对每组任务对独立计算比例，再对三个任务对等权平均。

$$
D_g=\frac{\sum_{l\in g}\|X_l-Y_l\|_F^2}{\sum_l\|X_l-Y_l\|_F^2},
\qquad
H_g=\frac{\sum_{l\in g}(\|X_l\|_F^2+\|Y_l\|_F^2)}{\sum_l(\|X_l\|_F^2+\|Y_l\|_F^2)}.
$$

表中差平方、更新能量以及负余弦位置比例均为百分数。组和模块属于不同的汇总层次，不跨层次相加。""")
    rows=[]
    for b in BATCHES:
        for level,names in [('module',MODULES),('group',['ffn__wi','ffn__wo','encoder__self_attn__v','decoder__cross_attn__o'])]:
            t=summary(b,"profile",level).set_index("stratum")
            for name in names:
                z=t.loc[name]
                rows.append([b,LABELS[name],stat(z,'weight_cos'),stat(z,'weight_abs_cos'),
                             *[pct(z,k) for k in ['weight_negative_fraction','weight_diff_fraction','weight_energy_fraction']]])
    grid(["批次","模块或组","有符号余弦","余弦绝对值","负余弦比例","差平方份额","更新能量份额"],rows)
    put("""- **FFN wo** 的更新能量占比只有 4% 至 5%，差平方份额却超过五分之一。012 中约 24% 的同位置任务对余弦为负，余弦绝对值均值约 0.763，明显高于有符号均值约 0.465。任务差异既可能表现为方向改变，也可能表现为同一主方向的符号改变。
- **FFN wi** 在两批均有超过 0.96 的平均余弦，但自身更新能量份额高，差平方份额也大。共享方向仍可能需要任务特有的幅值。
- **编码器自注意力 V** 只占约 2% 的能量，差平方份额为 7.7% 和 12.9%，是 FFN wo 以外值得检查的位置。**解码器自注意力 Q/K** 的现有任务差异很小，应结合单步回归对 Q/K 的结构性影响解读。
- 高相似度可以提示测试共享的候选位置。它也可能直接来自已有共享约束，无法证明进一步共享没有代价。负余弦来自最终更新，不能直接证明训练中的梯度冲突或负迁移。

### 4.2 深度与极端位置

分别列出两栈中任务余弦最低的三个适配位置。块号从 1 开始。按任务对平均后再比较各位置，结果属于事后描述。完整 192 处均在 profile_summary.csv 的 site 中。""")
    rows=[]
    for b in BATCHES:
        t=summary(b,"profile","site")
        for stack in ['encoder','decoder']:
            for _,z in t[t.stratum.str.startswith(stack)].nsmallest(3,'weight_cos_mean').iterrows():
                path=z.stratum.split('.')
                rows.append([b,stack,int(path[2])+1,path[-2]+"."+path[-1],stat(z,'weight_cos'),
                             stat(z,'weight_private_ratio'),stat(z,'effective_rank')])
    grid(["批次","栈","块","适配位置","任务余弦","私有比","有效秩"],rows)
    put(r"""## 5. 私有层核与门控的实际尺度

记 $S$ 为共享部分，$P$ 为门控后的私有部分，$W=S+P$。以下统计分别在层核空间和实际更新空间计算。每个位置的私有比为 $\rho=\|P\|_F/\|W\|_F$，拼接私有比为 $\sqrt{\sum_l\|P_l\|_F^2/\sum_l\|W_l\|_F^2}$。私有比可以超过 1，不能解释为性能贡献百分比。

### 5.1 门控分布

每颗种子先在 192 个位置取分位数再汇总。末列为门控偏离 0.5 的局部代数尺度 $|g-0.5|\cdot\|\Delta W(D)\|_F/\|W\|_F$，由现有权重直接计算，无模型替换或推理。""")
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,'contribution').iterrows():
            rows.append([b,LABELS[z.task],*[stat(z,k,digits=4) for k in
                         ['gate','gate_p5','gate_p50','gate_p95','weight_vs_gate05']]])
    grid(["批次","任务","均值","P05","P50","P95","门控偏离尺度"],rows)
    figure("08_gate_private_by_depth","任务门控与门控后私有贡献的分栈深度曲线")
    put("""图中上两行为门控，下两行为私有比。第一个编码块和解码末段的门控有局部抬升，C-MAPSS 在解码末段的私有比也偏高。个别块的私有比种子间波动较大。门控数值集中在 0.5 附近，gate 与实际私有比的相关性较弱。门控与私有参数的乘积决定当前更新，两者存在尺度自由度，单个检查点无法识别门控对训练过程的独立作用。

### 5.2 各组成部分范数

先对每个位置取 Frobenius 范数再平均。第一张表为 4 × 4 层核。第二张表为映射到输入输出空间后的实际权重。私有比为每个位置先做除法所得的均值。""")
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,'contribution').iterrows():
            rows.append([b,LABELS[z.task],*[stat(z,k) for k in ["core_shared_norm","raw_core_private_norm",
                        "core_private_norm","core_effective_norm","core_private_ratio","core_cos"]]])
    grid(["批次","任务","共享核","原始私有核","门控私有核","有效核","核私有比","共享与私有核余弦"],rows)
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,'contribution').iterrows():
            rows.append([b,LABELS[z.task],*[stat(z,k) for k in ["weight_shared_norm","weight_private_norm",
                        "weight_effective_norm","weight_private_ratio","weight_joint_private_ratio","weight_cos"]]])
    grid(["批次","任务","共享更新","门控私有更新","完整更新","位置私有比","拼接私有比","共享与私有余弦"],rows)
    put(r"""### 5.3 共享和私有部分会抵消吗

若 $\langle S,P\rangle_F<0$，共享和私有在这部分方向上互相抵消。更严格的条件 $\|S+P\|_F<\|S\|_F$ 表示加上私有项后总范数下降。前者只在余弦有定义的位置统计，后者计入所有位置。下表比例均为百分数，最后一列为拼接后用内积计算的余弦。""")
    rows=[]
    for b in BATCHES:
        for _,z in summary(b,'contribution').iterrows():
            rows.append([b,LABELS[z.task],*[pct(z,k) for k in ["core_opposing","core_shrinks",
                         "weight_opposing","weight_shrinks","weight_private_exceeds_effective"]],stat(z,"weight_joint_cos")])
    grid(["批次","任务","层核负余弦","层核收缩","权重负余弦","权重收缩","私有比大于 1","拼接余弦"],rows)
    put("""各任务的平均共享与私有余弦均为正，局部抵消同时存在。012 的 CWRU 在约 31% 的位置出现负余弦，约 26% 的位置出现净收缩。按全局拼接统计，各任务仍为正余弦。训练完成后，私有部分既会沿共享方向增强或削减幅度，也会改变方向。任务间的私有余弦普遍远低于完整更新余弦，支持已经存在任务特异性。要区分共享和私有分支对预测质量的作用，仍需另行授权的性能研究。

## 6. 结论边界与后续假设

| 问题 | 数据能给出的判断 |
|---|---|
| TR4 是否只用了一个方向 | 没有。各位置均达数值秩 16，按 95% 能量约需 3 个方向，任务平均熵秩高于 LoRA16。 |
| 是否存在冗余 | 多数组的能量集中，尤其 wo 的输出因子。逐层可压缩性有直接支持，减少跨层共享宽度会造成多少损失需要联合分解。 |
| 哪些位置值得优先保留表达能力 | 编码器自注意力 Q 的 LoRA16 局部尾项最大。wo 的单位置秩低，任务差异却集中。给这两类投影相同的秩和私有预算未必合适。 |
| 门控、私有部分分别做了什么 | 现有门控幅值范围窄，私有核与映射到权重后的实际残差仍有可观尺度。任务间确有方向或幅度差异，预测收益及因果机制无法由此确认。 |
| 是否应该增加独立分支 | 可以把编码器 Q 的层级独立方向、wo 的任务独立幅度及 V 的局部残差列为候选。需要在相同总预算下、用验证集比较，并控制任务差异、层级共享与秩变化。 |
| 能否解释 LoRA1 与 LoRA16 性能接近 | LoRA16 主方向能量高与低秩方法有竞争力的假设一致。原生 LoRA1 的方向、训练轨迹、被截断尾项的功能作用仍需分别判断。 |

## 7. 结果索引与复现

所有 CSV 位于 [010 目录](results/010/tr_weights/) 与 [012 目录](results/012/tr_weights/)。每类逐位置数据均保留 seed、任务或任务对、位置路径与分组。层核和权重的共享位置使用相同的 site 匹配。""")
    grid(['文件','内容','010','012'],[[name,desc,*[f'[打开](results/{b}/tr_weights/{name})' for b in BATCHES]] for name,desc in [
        ("summary.json","总体结果与数值核验"),
        ("diagnostics.json","零分母、近零奇异值与重构误差"),
        ("checkpoints.csv","路径、种子、缩放、参数量、最佳轮次与指纹"),
        ("validation.csv","逐位置随机分支与抽样稠密核验"),
        ("spectra.csv","逐位置奇异值 s01 至 s16 及有效秩"),
        ("truncation.csv","各位置 1、2、4、8、9、12、16 阶精确数学尾项"),
        ("cores.csv","共享、有效及门控前后私有核奇异值"),
        ("factors.csv","各组输入输出因子奇异值"),
        ("pairs.csv","各任务对的层核、权重与私有余弦"),
        ("pair_distances.csv","同位置差平方、能量与方向项"),
        ("contribution.csv","门控与实际私有贡献"),
        ("profile_summary.csv","每种子先平均任务或任务对的分层统计"),
        ("contrasts_seed.csv","同种子配对差异"),
        ("correlation_summary.csv","逐种子相关系数的汇总")]])
    put(r"""同名 _seed.csv 按种子汇总，_summary.csv 是四种子均值与样本标准差。level 可取 all、family、stack、module、kind、group、projection、depth、depth_bin、stack_depth、site。共享因子只按全局、分组和投影汇总。stratum 给出该层次的名称。ew_ 为能量权重，joint_ 为拼接统计，_sd 为样本标准差。truncation 的全局统计包含 1 至 16 的所有秩。profile 为三任务或三对的模型内平均，逐任务数值见各自原表。

从 TR 项目根目录执行。检查点缓存依据脚本、配置、权重和明细文件的 SHA-256 校验。默认复用已核验的种子与方法。首条 Python 命令加 --force 可重算所有局部权重。下列命令只产生本章结果。

~~~bash
export D=analysis/010_012_weight_diagnostics
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
nice -n 15 .venv/bin/python -Bu "$D/scripts/tr_weights.py"
nice -n 15 .venv/bin/python -Bu "$D/scripts/tr_weights_report.py"
nice -n 15 .venv/bin/python -Bu "$D/scripts/tr_weights_figures.py"
nice -n 15 .venv/bin/python -Bu "$D/scripts/tr_weights_chapter.py"
~~~
""")
    chapter="\n\n".join(chunks)+"\n"
    assert "nan ±" not in chapter and "± nan" not in chapter
    links=re.findall(r'\]\(([^)]+)\)',chapter)
    assert all((D/link).exists() for link in links)
    for block in chapter.split('\n\n'):
        if block.startswith('|'):
            assert len({line.count('|') for line in block.splitlines()})==1
    tmp=D/'TR_WEIGHTS.tmp'
    tmp.write_text(chapter,encoding="utf8")
    tmp.replace(D/'TR_WEIGHTS.md')
    print(f"TR_WEIGHTS.md  {len(chapter)} characters, {len(chunks)} sections and blocks")


if __name__=="__main__":
    main()
