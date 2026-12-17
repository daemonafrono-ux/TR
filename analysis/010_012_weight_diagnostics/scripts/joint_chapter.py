"""Build the Chinese diagnostic chapter directly from audited weight geometry tables."""
import os
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BATCHES=('010','012')
RANKS=(16,1)
SEEDS=(7,42,3407,2025)
MODES=('raw','unit')
STRATEGIES=('separate','ffn_cross','self_attn_cross','attn_cross')
GROUPS={f'{path}__{p}':f'{short}-{p.upper()}' for short,path in
        [('E','encoder__self_attn'),('D','decoder__self_attn'),('X','decoder__cross_attn')] for p in 'qkvo'}
GROUPS.update(ffn__wi='FFN-wi',ffn__wo='FFN-wo')
OUTPUT=[]


def para(msg):
    OUTPUT.append(msg.strip()+'\n')


def table(header,body):
    def line(vals):
        assert len(vals)==len(header)
        return '| '+' | '.join(map(str,vals))+' |'
    para('\n'.join([line(header),line(['---']+['---:']*(len(header)-1))]+[line(r) for r in body]))


def folder(b,r):
    return ROOT/'results'/b/('joint' if r==16 else 'joint_lora1')


@lru_cache(None)
def load(b,r,name,summary=True):
    return pd.read_csv(folder(b,r)/(name+('_summary' if summary else '_by_seed')+'.csv'),dtype={'batch':str})


def get(b,r,name,**fields):
    df=load(b,r,name)
    mask=np.ones(len(df),dtype=bool)
    for key,val in fields.items():
        mask &= df[key].to_numpy()==val
    assert mask.sum()==1,(b,r,name,fields)
    s=df.loc[mask].iloc[0]
    assert s.seeds==4
    return s


def row(b,r,mode,k,method='both',subset='all',strategy='ffn_cross'):
    return get(b,r,'policies',basis=mode,method=method,strategy=strategy,k=k,subset=subset)


def fmt(z,key='error',pct=True,d=2):
    m=100 if pct else 1
    x,y=z[f'{key}_mean']*m,z[f'{key}_sd']*m
    assert np.isfinite(x+y)
    if x==0 and y==0:
        return '0'
    return f'{x:.{d}f} ± {y:.{d}f}'


def shares(b,r):
    p=load(b,r,'policies',False)
    p=p[(p.strategy=='ffn_cross')&(p.method=='both')&(p.k==16)&(p.basis=='raw')].pivot(index='seed',columns='subset',values='sum_energy')
    q=p.ffn/p['all']*100
    return f'{q.mean():.2f} ± {q.std():.2f}'


def image(name,desc):
    para(f'![{desc}](figures/joint/{name}.png)\n\n[{desc}，矢量版](figures/joint/{name}.pdf)')


para('''# 诊断二　LoRA 的低秩方向能否跨层共用

[返回总报告](DIAGNOSTIC_REPORT.md) · [批次 010 的 LoRA16 表](results/010/joint/) · [批次 010 的 LoRA1 表](results/010/joint_lora1/) · [批次 012 的 LoRA16 表](results/012/joint/) · [批次 012 的 LoRA1 表](results/012/joint_lora1/) · [图 3–5 全集](figures/joint/)

## 一、主要发现

**单层只需很少的方向，跨层叠起来仍可能需要很多方向。** 在 010 和 012 中，LoRA16 每层单独保留一个方向可分别保留约 91% 和 92% 的原始能量。但沿用 TR4 的 14 组，每组用 16 个输入方向和 16 个输出方向，双侧投影误差仍为约 40% 和 37%。两个数字使用不同单位。40% 的相对范数误差对应约 16% 的能量损失。

**LoRA1 给出了最直接的反例。** 它的单层更新严格为秩一，12 层注意力组用宽度 12 就能完整覆盖，24 层 FFN 组用 16 维仍会丢失方向。当前分组下，LoRA1 在宽度 16 的全部残差来自 FFN。缩到宽度 9 后，注意力的残差也会出现。

**最先检查 FFN 和编码器自注意力的 Q。** 前者影响全模型的能量统计，后者对共享宽度的要求最高。解码器自注意力的多数组更容易覆盖。同时，维持宽度不变的拆组比较会增加参数量，实际选结构时还要看同预算比较。

所有数字依据 010 A 和 012 A 原始 100 轮训练中各自保留的最佳检查点。每个批次独立统计种子 7、42、3407、2025。表中均值 ± 样本标准差均先在每个种子内汇总，再按四个种子等权统计。只做 CPU 权重运算。以下结论限于矩阵几何与近似误差，不能说明测试性能、收敛速度或负迁移。''')

body=[]
for b in BATCHES:
    for r in RANKS:
        for m in MODES:
            z=row(b,r,m,16)
            body.append([b,f'LoRA{r}',m,fmt(row(b,r,m,1,'independent'),'energy'),fmt(row(b,r,m,9)),fmt(z),fmt(z,'lower_bound'),fmt(z,'energy')])
para('全模型按原始能量加权计算的结果标为 raw。逐层除以各自的 Frobenius 范数后重新分解、等权计分的结果标为 unit。下表中能量和误差均以百分数表示。误差下界只利用输入和输出两侧的秩限制。')
table(['批次','方法','统计','单层 E(1)','共享误差 k9','共享误差 k16','k16 下界','k16 保留能量'],body)

para('''## 二、检查点、方向与计算

每个训练实例取对应批次根目录 summary.json 所指的原始 A 实例。由 100 个验证记录重新取得最小 selection_score，在并列时优先较早的 step。逐项核对检查点索引、实验摘要和存档中引用的检查点，核验文件 SHA-256、冻结运行时代码、基座指纹、PEFT 依赖、适配位置、任务顺序与匹配的验证划分。010 的第三任务为 psm-old，012 为 tep。这里没有根据测试指标挑选检查点，也没有调用模型前向。

PEFT 的 Linear 增量按输出 × 输入存储。这里统一成输入 × 输出，取 **D = (α/r) AᵀBᵀ**。LoRA1 的 α=2，LoRA16 的 α=32，两个比例都是 2。逐模块读取并验证缩放、fan_in_fan_out 等配置。每个检查点有 192 个唯一位置。每组种子的 ffn_cross 成员名称、顺序、尺寸与对应 TR4 的 adapter_groups.json 逐个相同。其余分组按归档的 group_name 函数重算。''')
table(['分组策略','组数','注意力分组','FFN 分组'],[
    ['separate',16,'E、D、X 各分 Q/K/V/O，每组 12 层','编码器、解码器各分 wi/wo，每组 12 层'],
    ['ffn_cross',14,'与 separate 相同','合并编码器与解码器的同类投影，每组 24 层'],
    ['self_attn_cross',10,'E 与 D 同类投影合并成 24 层，X 保留 12 层','与 ffn_cross 相同'],
    ['attn_cross',6,'E、D、X 同类投影合并，每组 36 层','与 ffn_cross 相同']])
para('''E 表示编码器自注意力，D 表示解码器自注意力，X 表示解码器交叉注意力。四种分组覆盖同一组 192 个矩阵。分组变更时没有重训权重。

### 分解与重构

1. 用 float64 对 Aᵀ 和 B 做薄 QR 分解。对两个小三角矩阵的缩放乘积做 SVD，再乘回 Q，得到 Dᵢ = Uᵢ Sᵢ Vᵢᵀ。每层独立截断保留前 k 个奇异值，损失平方等于剩余奇异值的平方和。
2. 输入侧对所有 Uᵢ Sᵢ 横向拼接做薄 SVD，输出侧对所有 Vᵢ Sᵢ 横向拼接做薄 SVD。其左 Gram 矩阵分别等于各层 Dᵢ Dᵢᵀ、Dᵢᵀ Dᵢ 之和，给出与用户指定大矩阵相同的非零奇异值和相应方向。unit 版本先按层除以 ‖Dᵢ‖F。所有谱的 E(k) 取前 k 个奇异值平方占比，R90、R95、R99 分别取首次达到 90%、95%、99% 的最小整数秩。表中秩为四次整数秩的平均，可能带小数。
3. 对每组取前 k 个输入和输出正交基 P、Q，完成双侧投影 D̂ᵢ = P(Pᵀ Dᵢ Q)Qᵀ。误差为组内或全模型残差平方和与原矩阵平方和之比的平方根。unit 误差是逐层相对误差的均方根。独立 SVD 只约束每层自己的秩，共享 SVD 要求组内所有位置共用 P、Q。LoRA1 不报告虚构的第二及更高单层奇异方向。共享宽度超过该组可用方向时，按完整支撑空间计分。
4. 任何共享宽度 k 的近似，在某一侧最多保留该侧 E(k)。组内双侧误差至少为 √[1−min(E输入, E输出)]。全局先对各组误差下界平方按组能量或层数加权，再开根号。该界适用于表示给定 LoRA 更新的误差。双侧投影允许每层有任意 k×k 中间矩阵，真实三核 TR 还有中间矩阵和层模态约束。因而双侧投影值不能直接当作 TR 最优误差的上界或下界。
5. 共享基宽度 k 和环秩不同。TR(4,4,s) 两侧宽度的上限为 4s，s=2、3、4 对应 k=8、12、16。TR(3,3,3) 两侧对应 k=9。另将每层 Dᵢ 向量化后按层叠起，利用两两 Frobenius 内积计算层模态谱。TR(4,4,s) 的层模态上限为 16。即使 s 增大，这个上限仍保留。层模态与两侧宽度的约束要同时考虑。''')

para('## 三、独立截断、共享宽度与分组代价')
for b in BATCHES:
    para(f'### 批次 {b}')
    body=[]
    for m in MODES:
        body.append([m]+[fmt(row(b,16,m,k,'independent')) for k in (1,2,4,8,9,16)])
    para('LoRA16 每层单独截断后的全模型相对误差，单位为百分数。LoRA1 每层独立保留秩一时误差为零。')
    table(['统计','k1','k2','k4','k8','k9','k16'],body)
    body=[]
    for r in RANKS:
        for m in MODES:
            for strategy in STRATEGIES:
                body.append([f'LoRA{r}',m,strategy]+[fmt(row(b,r,m,k,strategy=strategy)) for k in (4,8,9,12,16,24,32)])
    para('以下各行按相同共享宽度比较全模型双侧相对误差，单位为百分数。')
    table(['方法','统计','分组','k4','k8','k9','k12','k16','k24','k32'],body)
    image(f'fig4_{b}_reconstruction',f'图 4　批次 {b} 的共享和独立重构误差')

para('''### 拆组能带来什么

同宽比较时，16 组比 14 组多两个 FFN 组。k=16 时仅这两个新增组就需要 122,880 个输入和输出因子参数。此时 separate 的重构改善同时受益于新增的独立容量。

以下仅看每次合并所直接影响的投影。每组的输入和输出因子参数为 k × (输入维度 + 输出维度)。因此两个 k8 组与一个 k16 组合计使用同样多的因子参数。表中给出 LoRA16 的三种数值，分别是拆开 k16、拆开 k8 和合并 k16。差值按同种子计算合并 k16 减拆开 k8，负值代表合并后误差更小。误差为百分数，差值为百分点。''')
body=[]
for b in BATCHES:
    for m in MODES:
        for prev,alt,subset,name in [('separate','ffn_cross','ffn','E+D FFN'),('ffn_cross','self_attn_cross','self_attention','E+D 自注意力'),('self_attn_cross','attn_cross','attention','自注意力+X')]:
            z=get(b,16,'merge_contrasts',initial_name=prev,alternative_name=alt,basis=m,subset=subset,k=8,metric='matched_budget')
            body.append([b,m,name,fmt(row(b,16,m,16,subset=subset,strategy=prev)),fmt(z,'initial'),fmt(z,'alternative'),fmt(z,'delta'),f'{int(z.alternative_wins)}/4'])
table(['批次','统计','范围','拆开 k16','拆开 k8','合并 k16','同预算差值','合并更小'],body)
para('''这些结果支持保留 ffn_cross 作为候选。合并 FFN 在同宽下会损失很多表达能力，但在相同因子预算下，相对各自只有 8 维的方案，合并成 16 维能利用不同组的能量差异。归一化后收益明显缩小。最后一步合并自注意力和交叉注意力的同预算改善较小，绝对误差仍高，不建议仅为压缩而继续合并。两组基拼起来本来就能给出一个更宽的共同空间，因而同预算误差下降也不能证明方向相同。真实 TR 的层模态宽度并不会随合并自动翻倍。

两个方法各自对自己的权重计算。下一表是相同种子下 LoRA16 与 LoRA1 共享误差之差，单位为百分点。低误差只说明该权重更容易压进同样宽的基。''')
body=[]
for b in BATCHES:
    for m in MODES:
        for k in (9,16):
            z=get(b,16,'lora16_minus_lora1',basis=m,subset='all',strategy='ffn_cross',k=k)
            body.append([b,m,k,fmt(z,'delta'),f'{int(z.alternative_wins)}/4'])
table(['批次','统计','宽度','LoRA16 减 LoRA1','LoRA16 误差更小'],body)

para('''## 四、层间差异与能量集中

192 个位置中，48 个属于 FFN。下表列出它们占所有原始更新平方范数的比重，以及 ffn_cross 在 k16 的分项误差。各项均以百分数表示。''')
body=[]
for b in BATCHES:
    for r in RANKS:
        body.append([b,f'LoRA{r}',shares(b,r)]+[fmt(row(b,r,m,16,subset=sub)) for m in MODES for sub in ('attention','ffn')])
table(['批次','方法','FFN 能量占比','注意力 raw','FFN raw','注意力 unit','FFN unit'],body)
para('''**高能量层会掩盖部分差异。** 下表对单侧基做一次交叉检查。第一列能量使用原始联合分解、原始权重评分。第二列保持同一套基，只把各层分数改成等权平均。第三列先将各层单位化，再重新求等权目标下的最优基。第二列与第一列的差距表示评分权重的影响，第三列相对第二列的恢复量表示重新分配方向的收益。有效层数为各层原始能量份额平方和的倒数，24 层能量相等时取 24。''')
body=[]
for b in BATCHES:
    for r in RANKS:
        for g in ('ffn__wi','ffn__wo'):
            for side in ('input','output'):
                raw,unit=[get(b,r,'joint',strategy='ffn_cross',group=g,basis=m,side=side) for m in MODES]
                body.append([b,f'LoRA{r}',GROUPS[g],'入' if side=='input' else '出',fmt(raw,'E16'),fmt(raw,'score_equal_E16'),fmt(unit,'E16'),fmt(raw,'effective_layers',False,1)])
table(['批次','方法','组','侧','原始 E16 (%)','只改等权 (%)','重新分解 (%)','有效层数'],body)
para('''以 012 的 LoRA16 FFN-wo 输入侧为例。16 维基按原始能量看覆盖了约 87%，让每层平等计分后只剩约 63%。即使重新求等权最优基，覆盖也仅回到约 65%。这说明多个小范数层的方向未被大范数层覆盖。unit 的统计意义是让每层权重相同，仍然没有利用输入激活或损失敏感性。''')

para('''### 不同投影的需求

以下为 14 组下的 LoRA16，各投影合并 E、D、X 后的双侧 k16 误差，单位为百分数。基仍独立按原 14 组求解。''')
body=[]
for b in BATCHES:
    for m in MODES:
        body.append([b,m]+[fmt(row(b,16,m,16,subset=q)) for q in ['q','k','v','o','wi','wo']])
table(['批次','统计','Q','K','V','O','wi','wo'],body)
para('''综合等权误差，V 最容易覆盖，O 其次，Q 最难。012 原始能量加权的 O 和 V 非常接近。具体难点集中在 E-Q，它的单层主方向本身也只保留约六成能量。D-Q 与 D-K 的情况不同，两者的等权 R95 普遍低于 16。不能依据 Q、K、V、O 的全局平均给所有堆栈统一降秩。

对 24 层 FFN，若只考虑 16 维层模态，任意 TR(4,4,s) 都受下表的额外误差下界约束。各侧的保留能量不能相乘，三个误差下界也不能相加。''')
body=[]
for b in BATCHES:
    for r in RANKS:
        for m in MODES:
            z=[get(b,r,'layer_mode',strategy='ffn_cross',group=g,basis=m) for g in ('ffn__wi','ffn__wo')]
            body.append([b,f'LoRA{r}',m]+[fmt(a,key,key!='R95') for a in z for key in ('R95','layer_lower_bound')])
table(['批次','方法','统计','wi 层 R95','wi 下界 (%)','wo 层 R95','wo 下界 (%)'],body)

para('''## 五、相似的是哪一侧

对层 i、j，分别计算首个左、右奇异向量的绝对余弦，相乘得到首个秩一方向的绝对 Frobenius 余弦。带符号的乘积也保存在 rank1_signed。每层 SVD 可以同时改变一对向量的符号，乘积保持不变。对前 k 维还计算 ‖UᵢᵀUⱼ‖F²/k，即平均主角余弦平方，输出侧同理。该度量与单向量绝对余弦不同。LoRA1 只有一对有效方向。

注意力中常见的是**单侧方向更接近**。LoRA16 的 Q、K、V 在输入侧的相似性普遍高于输出侧。O 的情况反过来。对于 768 维独立各向同性方向，绝对余弦的参照量约为 √[2/(π×768)] ≈ 0.029，4 维随机子空间的平均主角余弦平方期望约为 4/768 ≈ 0.0052。这些仅是量级参照。以 X-V、X-O 为例，前 4 维的重合度同样具有明显的侧别差异。''')
body=[]
for b in BATCHES:
    for g,short in GROUPS.items():
        if short not in ('E-Q','D-K','X-V','X-O','FFN-wi','FFN-wo'):
            continue
        z=get(b,16,'similarity',strategy='ffn_cross',group=g,relation='all')
        body.append([b,short]+[fmt(z,k,False,4) for k in ('input_abs','output_abs','in_sub4','out_sub4','rank1_abs')])
table(['批次','代表组','输入绝对余弦','输出绝对余弦','输入前 4 维','输出前 4 维','秩一绝对余弦'],body)
para('''以下仅看 FFN 编解码器之间的 12×12 个无序跨栈对。相比同一栈内相邻层，跨栈同时对齐两侧的情况很少。跨层复用一侧因子、为另一侧保留分层自由度，值得作为独立假设验证。''')
body=[]
for b in BATCHES:
    for r in RANKS:
        for g in ('ffn__wi','ffn__wo'):
            a,z=[get(b,r,'similarity',strategy='ffn_cross',group=g,relation=t) for t in ('adjacent','cross_family')]
            body.append([b,f'LoRA{r}',GROUPS[g]]+[fmt(z,k,False,5) for k in ('input_abs','output_abs','rank1_abs')]+[fmt(a,'rank1_abs',False,5)])
table(['批次','方法','组','跨栈输入','跨栈输出','跨栈秩一','栈内相邻秩一'],body)
para('''相邻限定为同一堆栈、同类投影且深度相差 1。编码器最后一层和解码器第一层分开计。任一 12 层组有 66 对，其中 11 对相邻、55 对同栈非相邻。任一 24 层 FFN 组有 276 对，其中 22 对相邻、110 对同栈非相邻、144 对跨栈。所有对都排除对角线。统计表还保留 all_except_adjacent、按两层范数乘积加权的版本和完整矩阵余弦。

以首两奇异值相对间距不超过 5% 为近简并警示。010 的 LoRA16 只有种子 42 的 E-O 第 6 层触发，间距约 4.98%。012 只有种子 7 的 X-V 第 2 层触发，间距约 4.54%。涉及这些层的单向量方向更不稳定。下表核查同一组全部层对与去除警示层的结果。单独的 close_pair 行仅由触发警示的那个种子提供，故其跨种子标准差为空。''')
body=[]
for b,g in [('010','encoder__self_attn__o'),('012','decoder__cross_attn__v')]:
    for rel in ['all','well_separated']:
        z=get(b,16,'similarity',strategy='ffn_cross',group=g,relation=rel)
        body.append([b,GROUPS[g],rel]+[fmt(z,k,False,4) for k in ['input_abs','output_abs','in_sub4','out_sub4']])
table(['批次','组','层对','输入','输出','输入前 4 维','输出前 4 维'],body)

para('''## 六、参数约束下的探索

这里额外研究一个固定预算问题。以 LoRA1 的 427,776 个可训练参数为上限，保留原 4×4 层核和三任务路由结构。冻结同样的基座后，需要计入输入投影 22,272、共享层核 3,072、三份私有层核 9,216、门控 576，合计 35,136。组 g 的输入和输出因子需要 4sᵍ × (d输入 + d输出) 个参数。当前 14 组全部 s=4 需要 452,928 个参数，超过该严格上限。

下表针对 LoRA16 的权重，以各组双侧投影误差平方的加权和为目标，单位为相对误差百分数。固定方案使用同一组宽度评估两种目标。留一种子方案以另三个种子的目标均值为代价，用多选背包动态规划精确选宽度，在保留种子上重新求该宽度的最优单侧基，再计算其双侧误差。四折都轮换一次。**留出的是宽度选择，保留种子的基仍由它自身的权重求出。** raw 和 unit 分别选宽度，表中同一行的两列可能对应不同分配。''')
body=[]
for b in BATCHES:
    for label,desc in [('uniform_s4','全 s4，原结构'),('uniform_s3','全 s3'),('fixed_attn4_ffn3','注意力 4，FFN 3'),('fixed_attn3_ffn4','注意力 3，FFN 4'),('fixed_attn2_ffn6','注意力 2，FFN 6'),('fixed_decoder5','D 全部和 X-V 取 3，其余 4'),('cv_234','留一种子，s ∈ {2,3,4}'),('cv_23468','留一种子，s ∈ {2,3,4,6,8}')]:
        z=[get(b,16,'budget',strategy='ffn_cross',proposal=label,basis=m) for m in MODES]
        body.append([b,desc]+[q for a in z for q in [f'{a.params_mean:,.0f}',fmt(a,'proxy_error')]])
table(['批次','14 组方案','raw 平均参数','raw 误差','unit 平均参数','unit 误差'],body)
para('''保留 FFN 宽度、优先减少部分解码器注意力方向，是较易控制的实验。D 全部和 X-V 取 s=3，其他组取 s=4，共 422,208 参数。该结构利用了本次权重观察，属于探索性方案。另一条无需选具体分组的简单规则是注意力统一 s3，FFN 统一 s4，共 379,200 参数。

宽度分配的目标非常重要。把 FFN 扩到 s6 并把注意力全压到 s2 时，raw 损失可以降低，unit 损失却明显增大。该变化反映高能量位置在原目标中的权重。预算求解只优化两个单侧基构造的投影，忽略三核耦合和层模态上限。特别是 s6、s8 的理想投影仍可能无法由原层核表达。这些结果不能证明增加 FFN 秩一定提高任务性能，也不等价于已训练的候选模型。

**可检验的后续假设。** 对 E-Q 和 FFN，保留少数层级独立低秩残差，可能缓解方向无法共用的问题。对 X-V 保留更独立的输出，对 X-O 保留更独立的输入，可检查单侧复用是否比对称压缩更节省参数。建议先使用固定的同预算对照，在后续获准训练时再用验证集选择。现阶段未进行新训练或任务评估。''')

para('''## 七、逐组附表和图件

以下按批次与训练秩拆开。每组输入、输出均保留四种子的平均和样本标准差。能量列为百分数，R90、R95、R99 为方向数。各图的 PDF 可放大查看。图 3 虚线标记 16 维和 95% 能量。图 5 使用平方根色标显示较小的相似性，并在色条上标实际数值。attn_cross 的 36 层图含 E、D、X 三个 12 层对角块，可同时查看原组内、E 与 D 之间、E/D 和 X 之间的关系。''')

for b in BATCHES:
    for r in RANKS:
        para(f'### 批次 {b}，LoRA{r}')
        code=f'fig3_{b}_lora{r}_ffn_cross'
        if b=='012' and r==16:
            image(code,'图 3　批次 012 的 LoRA16 联合累计能量')
            image(f'fig5_{b}_lora{r}_attn_cross_input_abs','图 5a　批次 012 的 LoRA16 输入方向相似性')
            image(f'fig5_{b}_lora{r}_attn_cross_output_abs','图 5b　批次 012 的 LoRA16 输出方向相似性')
        def links(name):
            for ext in ['png','pdf']:
                assert (ROOT/f'figures/joint/{name}.{ext}').is_file()
            return ' · '.join([f'[{ext.upper()}](figures/joint/{name}.{ext})' for ext in ['png','pdf']])
        charts=[]
        for strategy in STRATEGIES:
            charts.append(['图 3',strategy,'联合能量曲线',links(f'fig3_{b}_lora{r}_{strategy}')])
        for strategy in ('ffn_cross','attn_cross'):
            kinds=[('input_abs','输入方向'),('output_abs','输出方向'),('rank1_abs','秩一方向')]
            if strategy=='attn_cross' and r==16:
                kinds.extend([('in_sub4','输入前 4 维'),('out_sub4','输出前 4 维')])
            for suffix,label in kinds:
                charts.append(['图 5',strategy,label,links(f'fig5_{b}_lora{r}_{strategy}_{suffix}')])
        table(['图号','分组','内容','文件'],charts)
        for mode in MODES:
            for side in ('input','output'):
                label='输入' if side=='input' else '输出'
                para(f'<details>\n<summary>{b}，LoRA{r}，{mode}，{label}侧联合能量与阈值秩</summary>')
                body=[]
                for g,short in GROUPS.items():
                    z=get(b,r,'joint',strategy='ffn_cross',group=g,basis=mode,side=side)
                    body.append([short,int(z.layers)]+[fmt(z,f'E{k}',True,1) for k in (4,8,9,12,16,32)]+[fmt(z,f'R{k}',False,2) for k in (90,95,99)])
                table(['组','层数','E4','E8','E9','E12','E16','E32','R90','R95','R99'],body)
                para('</details>')
        para(f'<details>\n<summary>{b}，LoRA{r}，逐组主方向的相邻与同栈非相邻比较</summary>')
        for label,key in [('输入方向','input_abs'),('输出方向','output_abs'),('主秩一矩阵','rank1_abs')]:
            body=[]
            for g,short in GROUPS.items():
                zs=[get(b,r,'similarity',strategy='ffn_cross',group=g,relation=rel) for rel in ['all','adjacent','nonadjacent_same_family','all_except_adjacent']]
                body.append([short]+[fmt(x,key,False,5 if key=='rank1_abs' else 4) for x in zs])
            table([label,'全部','同栈相邻','同栈非相邻','全部非相邻'],body)
        para('</details>')

para('''## 八、数值复核和复现

‖D‖F ≤ 10⁻¹² 时视作零更新，禁止单位化。相对首个奇异值 ≤ 10⁻¹² 的奇异值标为数值近零。核查只针对紧凑谱，省略的大矩阵结构性零值单独理解。下表联合近零项按四种策略全部记录计数，可能包含重复使用的同一组。每个种子共计算 46 个组条目 × 2 种权重 × 2 侧，保留 184 行联合谱统计。显式计算的双侧误差核查包括 k=9、16，抽核每种成员组合的第一层。FP32 列是每类第 1 层与 PEFT 稠密增量的相对差异。探针列指所有位置上局部线性更新与分解重构在相同随机向量下的最大相对差异，不包含任何样本或模型前向。''')
body=[]
for b in BATCHES:
    for r in RANKS:
        out=json.loads((folder(b,r)/'overview.json').read_text())
        n=out['checks_max']
        body.append([b,f'LoRA{r}',out['n_sites'],out['zero_total'],out['near_zero_single_sv'],out['near_zero_joint_sv_including_repeated_groups'],out['near_ties']]+[f'{n[k]:.2e}' for k in ['max_probe_relative_error_fp64','max_dense_peft_relative_error_vs_fp32','dense_projection_abs_error']])
table(['批次','方法','位置数','零更新','单层近零','联合近零','近简并','探针','与 FP32 差异','误差绝对差'],body)

mark=chr(96)
para('''### 结果索引

结果分别在 results/010、results/012 的 joint（LoRA16）和 joint_lora1（LoRA1）目录。每个 seed 子目录保留独立明细。各汇总目录下，_by_seed.csv 给出每个种子的值，_summary.csv 使用 _mean 与 _sd 记录四种子的均值和样本标准差。''')
table(['文件或文件名前缀','内容'],[
    ['seed*/audit.json','检查点、运行时和分析脚本哈希、分组计数、数值检查、输出文件 SHA-256'],
    ['seed*/sites.csv、membership.csv','192 个位置的原始谱与范数，各策略成员及顺序，深度从 1 开始'],
    ['seed*/spectra.csv、joint','每个紧凑奇异值、累计能量、阈值秩、能量集中度、两种评分权重'],
    ['seed*/projection_sites.csv','每个位置、每个基的单侧保留能量及双侧误差平方'],
    ['site_energies、layer_mode','独立单层统计、组内跨层向量化矩阵谱'],
    ['reconstruction、policies','分组、全模型和投影子集误差。切开共享组的子集不报告最优误差下界'],
    ['seed*/pairs.csv、pairs_summary.csv、similarity','每对层的方向、子空间和完整矩阵相似性，组内相邻、非相邻、跨栈分层汇总'],
    ['normalization_contrasts、merge_contrasts、lora16_minus_lora1','按种子配对的归一化、合并和方法间差值。方法差值仅在 joint 下'],
    ['budget、budget_choices、budget_contrasts','压缩候选、每个种子和组的 s 及成本、相对统一 s4 的配对差值'],
    ['overview.json','数值核查、14 组主结果及参数上限']])
para('从诊断目录执行以下命令。分析脚本读取冻结的批次运行时，每个批次使用独立进程。若检查点、代码和文件摘要一致则复用完成的种子。需要全量重算时给 joint.py 增加 --refresh。')
py='nice -n 15 ../../.venv/bin/python -Bu scripts/'
para(mark*3+'bash\n'+'export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'+'\n'.join([py+k for k in ['joint.py --batch 010','joint.py --batch 012','joint_report.py','joint_plots.py','joint_chapter.py']])+'\n'+mark*3)
doc='\n'.join(OUTPUT)
assert 'nan ±' not in doc and '± nan' not in doc
(ROOT/'JOINT.md').write_text(doc,encoding='utf-8')
print('Wrote JOINT.md',len(doc.splitlines()),'lines,',doc.count('<details>'),'detail sections',flush=True)
