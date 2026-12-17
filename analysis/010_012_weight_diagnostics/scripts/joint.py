"""Cross-layer LoRA1 / LoRA16 geometry. Reads the frozen A checkpoints only; never trains.
Run from the project venv with CUDA_VISIBLE_DEVICES='' and one CPU thread.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True

import numpy as np
import scipy.linalg as la
import torch
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
BATCHES = {'010': '010_DataV2_NoES100_EqualRel_AC_4seeds', '012': '012_TEP_NoES100_EqualRel_A_4seeds'}
SEEDS = (7, 42, 3407, 2025)
STRATEGIES = {'separate': 16, 'ffn_cross': 14, 'self_attn_cross': 10, 'attn_cross': 6}
K = (1, 2, 4, 8, 9, 12, 16, 24, 32, 48, 64)
LOW = (1, 2, 4, 8, 9, 16)
BOTH = (4, 8, 9, 12, 16, 24, 32)
COS = (1, 2, 4, 8, 9, 16)
EPS = 1e-12
GAP = .05


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def save_json(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def save_csv(path, records):
    tmp = path.with_suffix('.tmp')
    fields = list(dict.fromkeys(k for row in records for k in row))
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def best(base, summary, seed, name):
    row, = [r for r in summary['runs'] if r['seed'] == seed and r['method'] == name]
    run = Path(row['run_dir'])
    assert run.parent.samefile(base / f'seed{seed}')
    cfg = read(run / 'config.json')
    assert cfg['name'] == name and cfg['seed'] == seed and cfg['output_mode'] == 'numeric_expectation'
    assert cfg['epochs'] == row['epochs'] == 100
    rec = [json.loads(s) for s in (run / 'eval_metrics.jsonl').read_text().splitlines()]
    assert len(rec) == 100
    winner = min(rec, key=lambda x:(x['selection_score'], x['step']))
    idx = read(run / 'checkpoints/index.json')['best']
    assert idx == read(run / 'test_metrics.json')['checkpoint'] == read(run / 'experiment_summary.json')['best_checkpoint']
    assert (idx['epoch'],idx['step'],idx['score']) == (winner['epoch'],winner['step'],winner['selection_score'])
    assert idx['epoch'] == row['best_epoch'] and idx['step'] == row['best_step']
    ck = run / 'checkpoints' / idx['file']
    return run, cfg, read(run / 'adapter_groups.json'), dict(directory=str(run), best=idx, sha256=sha(ck))


@dataclass
class Site:
    path: str
    stack: str
    kind: str
    projection: str
    depth: int
    u: np.ndarray
    s: np.ndarray
    v: np.ndarray

    @property
    def norm(self):
        return float(la.norm(self.s))

    @property
    def gap(self):
        return 1 - self.s[1]/self.s[0] if len(self.s)>1 and self.norm > EPS else np.nan

    @property
    def family(self):
        return f'{self.stack}__{self.kind}'


def compact(a, b, scale):
    """Δ(in,out) = scale A.T B.T. The nonzero spectrum equals that of the small middle product."""
    q1, r1 = la.qr(a.T, mode='economic')
    q2, r2 = la.qr(b, mode='economic')
    x, s, yt = la.svd(scale * r1 @ r2.T, full_matrices=False)
    return q1 @ x, s, q2 @ yt.T


def extract(base, cfg, run, archive, tr, info):
    from trcore.model import load_model, dependency_info
    from trcore.config import Config
    from trcore.adapters import matrix_sites, group_name
    from trcore.engine import model_fingerprint
    runtime = read(base/'group_config.json')['runtime_sha256']
    for file in ['trcore/adapters.py','trcore/model.py','trcore/config.py']:
        assert read(run/'source_hashes.json')[file] == runtime[file] == sha(base/'runtime'/file)
    assert dependency_info() == read(run / 'dependencies.json')
    rank = cfg['lora_rank']
    method = f'lora{rank}'
    assert cfg['method'] == method and rank == archive['rank'] and rank in (1,16)
    assert cfg['lora_alpha'] == archive['alpha'] == 2*rank
    c = Config(**cfg)
    c.device, c.gpu = 'cpu', None
    assert model_fingerprint(c) == read(run / 'backbone_sha256.json')
    chk = torch.load(run/'checkpoints'/info[method]['best']['file'],map_location='cpu',weights_only=True)
    assert chk['epoch'] == info[method]['best']['epoch'] and chk['step'] == info[method]['best']['step']
    params = chk['parameters']
    model, _ = load_model(c, params['ts_projection.weight'].shape[1])
    model.load_trainable_state(params)
    model.eval()
    assert not any(m.training for m in model.modules())
    sites, layers, numerical = {}, [], defaultdict(float)
    paths = set()
    for stack, depth, kind, proj, parent, path in matrix_sites(model.base):
        layer = getattr(parent, proj)
        assert isinstance(layer.base_layer,torch.nn.Linear) and not layer.fan_in_fan_out
        assert layer.r['default'] == rank and layer.lora_alpha['default'] == 2*rank
        scale = float(layer.scaling['default'])
        assert scale == 2 and not layer.use_dora['default']
        key = 'backbone.base_model.model.' + path
        a, b = layer.lora_A['default'].weight, layer.lora_B['default'].weight
        assert torch.equal(a,params[key+'.lora_A.default.weight']) and torch.equal(b,params[key+'.lora_B.default.weight'])
        a, b = a.detach().double().numpy(), b.detach().double().numpy()
        u,s,v = compact(a,b,scale)
        assert a.shape==(rank,layer.in_features) and b.shape==(layer.out_features,rank) and np.all(np.isfinite(s))
        # Check every layer with independent probes. Also compare dense PEFT storage on depth 1.
        x = np.random.default_rng(2026+len(sites)).standard_normal((3,a.shape[1]))
        target = (x @ a.T) @ b.T * scale
        rec = ((x @ u) * s) @ v.T
        err = la.norm(target-rec) / max(la.norm(target), EPS)
        numerical['max_probe_relative_error_fp64'] = max(err,numerical['max_probe_relative_error_fp64'])
        assert err < 1e-10
        if depth==0:
            dw = layer.get_delta_weight('default').detach().double().numpy().T
            er = la.norm(dw - (u*s)@v.T)/max(la.norm(dw),EPS)
            numerical['max_dense_peft_relative_error_vs_fp32'] = max(er,numerical['max_dense_peft_relative_error_vs_fp32'])
            assert er < 1e-5
        z = Site(path,stack,kind,proj,depth+1,u,s,v)
        sites[path] = z
        paths.add(path)
        layers.append(dict(module=path,stack=stack,kind=kind,projection=proj,depth=depth+1,
                           d_in=a.shape[1],d_out=b.shape[0],scaling=scale,fan_in_fan_out=False,
                           frobenius=z.norm,zero=int(z.norm<=EPS),near_zero_sv=int((s <= s[0]*EPS).sum()),
                           gap12=z.gap,close_top2=int(z.gap <= GAP),
                           **{f's{i+1}':x for i,x in enumerate(s)},**spectrum(s, [k for k in LOW if k<=rank])))
    assert len(sites)==192==archive['site_count']==tr['site_count'] and paths==set(archive['sites'])
    assert tr['rank']==4 and tr['layer_routing']=='shared_private' and tr['compute']=='grouped_uv'
    info.update(numerical=dict(numerical), n_sites=len(sites), layer_zero=sum(r['zero'] for r in layers),
                layer_near_zero_sv=sum(r['near_zero_sv'] for r in layers),close_top2=sum(r['close_top2'] for r in layers))
    groups = {}
    for how, count in STRATEGIES.items():
        groups[how]=defaultdict(list)
        for z in sites.values():
            key = group_name(z.stack,z.kind,z.projection,how)
            groups[how][key].append(z)
        assert len(groups[how])==count
        for key, group in groups[how].items():
            group.sort(key=lambda z: (0 if z.stack=='encoder' else 1 if z.kind!='cross_attn' else 2,z.depth))
            assert len(group) in (12,24,36)
            assert len({(z.u.shape,z.v.shape) for z in group})==1
            if how=='ffn_cross':
                recg,=[g for g in tr['groups'] if g['name']==key]
                assert recg['members']==[dict(index=j,module=z.path) for j,z in enumerate(group)]
                assert (recg['layers'],recg['in_features'],recg['out_features'])==(len(group),group[0].u.shape[0],group[0].v.shape[0])
    return layers,groups


def spectrum(s, ks=K):
    eng = s**2
    if eng.sum() <= EPS**2:
        return {k: np.nan for k in [*(f'E{n}' for n in ks),'R90','R95','R99']}
    cumulative = np.cumsum(eng)/eng.sum()
    cumulative[-1]=1.
    return {**{f'E{n}':min(1.,cumulative[min(n,len(s))-1]) for n in ks},
            **{f'R{p}':int(np.searchsorted(cumulative,p/100)+1) for p in (90,95,99)}}


def similarity(group):
    """Record within-family depth adjacency. Never count encoder last and decoder first as adjacent."""
    u=np.stack([z.u for z in group])
    v=np.stack([z.v for z in group])
    rows=[]
    for i,j in itertools.combinations(range(len(group)),2):
        a,b=group[i],group[j]
        cross=a.family!=b.family
        dist=abs(a.depth-b.depth)
        rel='cross_family' if cross else 'adjacent' if dist==1 else 'nonadjacent_same_family'
        d=dict(index_i=i+1,index_j=j+1,site_i=a.path,site_j=b.path,family_i=a.family,family_j=b.family,
               depth_i=a.depth,depth_j=b.depth,relation=rel,depth_distance=dist,
               energy_weight=a.norm*b.norm,close_pair=int(min(a.gap,b.gap)<=GAP))
        x=u[i].T@u[j]
        y=v[i].T@v[j]
        for k in (k for k in COS if k<=len(a.s)):
            if min(a.norm,b.norm)<=EPS or a.s[k-1]<=a.s[0]*EPS or b.s[k-1]<=b.s[0]*EPS:
                d[f'in_sub{k}']=d[f'out_sub{k}']=np.nan
                if k==1:
                    d.update(input_abs=np.nan,output_abs=np.nan,rank1_abs=np.nan,rank1_signed=np.nan)
                continue
            d[f'in_sub{k}']=np.square(x[:k,:k]).sum()/k
            d[f'out_sub{k}']=np.square(y[:k,:k]).sum()/k
            if k==1:
                signed=x[0,0]*y[0,0]
                d.update(input_abs=abs(x[0,0]),output_abs=abs(y[0,0]),rank1_abs=abs(signed),rank1_signed=signed)
        d['full_cosine']=float((x*y*a.s[:,None]*b.s[None,:]).sum()/(a.norm*b.norm)) if min(a.norm,b.norm)>EPS else np.nan
        rows.append(d)
    return rows


def factor(group,side,denominators):
    # Each reduced block Ui Si has the same left Gram as Ui Si Vi^T.
    mat=np.concatenate([(z.u if side=='input' else z.v)*(z.s/d) for z,d in zip(group,denominators)],axis=1)
    Q,s,_=la.svd(mat,full_matrices=False,overwrite_a=True,check_finite=True)
    return Q[:,:max(K)],s


def group_stats(group,basis,test=False):
    """Keep raw and Frobenius-normalized objectives distinct, with out-of-objective scoring as well."""
    norm=np.array([z.norm for z in group])
    alive=norm>EPS
    if not alive.any():
        raise ArithmeticError('Entire group is zero. No directions identifiable.')
    denom=np.ones_like(norm) if basis=='raw' else np.where(alive,norm,np.inf)
    mass=norm**2
    weights=(norm/denom)**2
    share=mass/mass.sum()
    concentration=dict(max_share=share.max(),top2_share=np.sort(share)[-2:].sum(),
                       top4_share=np.sort(share)[-4:].sum(),effective_layers=1/(share@share),zero=int((~alive).sum()))
    detail=[]
    for i,z in enumerate(group):
        d=dict(index=i+1,module=z.path,family=z.family,projection=z.projection,depth=z.depth,norm=z.norm,weight=mass[i])
        for k in (k for k in LOW if k<=len(z.s)):
            d[f'independent_loss2_{k}']=float(z.s[k:]@z.s[k:]/mass[i]) if alive[i] else np.nan
        detail.append(d)
    spectra=[]
    vectors={}
    curves=[]
    check={}
    for side in ['input','output']:
        Q,s=factor(group,side,denom)
        vectors[side]=Q
        err=abs(float(s@s)/weights.sum()-1)
        check[f'{side}_energy_error']=err
        assert err<1e-10
        ev=spectrum(s)
        cum=np.cumsum(s**2)/(s@s)
        cum[-1]=1.
        for j,v in enumerate(s):
            spectra.append(dict(side=side,index=j+1,singular_value=v,cumulative=cum[j]))
        curves.append(dict(side=side,dim=Q.shape[0],total_energy=s@s,
                           compact_spectrum_size=len(s),near_zero_sv=int(np.sum(s<=s[0]*EPS)),**concentration,**ev))
    Q= vectors['input']
    R= vectors['output']
    for i,z in enumerate(group):
        d=detail[i]
        if not alive[i]:
            for key in ('input','output'):
                for k in K:
                    d[f'{key}_E{k}']=np.nan
            for k in BOTH:
                d[f'both_loss2_{k}']=np.nan
            continue
        x=Q.T @ z.u
        y=R.T @ z.v
        for side,f in [('input',x),('output',y)]:
            curve=np.cumsum(np.sum((f*z.s)**2,axis=1))/mass[i]
            for k in K:
                d[f'{side}_E{k}']=1. if k>=len(group)*len(z.s) else min(1.,curve[k-1])
        # ||D-PDQ||_F^2 = ||D||_F^2 - ||Qin.T D Qout||_F^2
        core=(x[:max(BOTH)]*z.s) @ y[:max(BOTH)].T
        captured=np.square(core).cumsum(0).cumsum(1)
        for k in BOTH:
            idx=min(k,len(captured))-1
            # If k covers the complete compact factor space, the exact error is zero.
            delta=1-captured[idx,idx]/mass[i]
            assert delta>=-1e-10
            if k>=len(group)*len(z.s):
                assert abs(delta)<1e-10
                delta=0.
            d[f'both_loss2_{k}']=max(0.,delta)
        if test and i==0:
            dense=(z.u*z.s) @ z.v.T
            for k in (9,16):
                direct=la.norm(dense-Q[:,:k]@(Q[:,:k].T@dense@R[:,:k])@R[:,:k].T)/norm[i]
                check['dense_projection_abs_error']=max(check.get('dense_projection_abs_error',0),
                    abs(float(direct-np.sqrt(d[f'both_loss2_{k}']))))
            assert check['dense_projection_abs_error']<1e-10
    for row in curves:
        side=row['side']
        for k in K:
            ev=np.array([d[f'{side}_E{k}'] for d in detail])[alive]
            eq=np.mean(ev)
            weighted=np.average(ev,weights=mass[alive])
            row[f'score_equal_E{k}']=eq
            row[f'score_weighted_E{k}']=weighted
            assert abs(row[f'E{k}']-(weighted if basis=='raw' else eq))<1e-10
    return curves,spectra,detail,check


def reconstruction(rows,basis):
    rows=[r for r in rows if r['norm']>EPS]
    mass=np.array([r['weight'] for r in rows])
    records=[]
    for method,ranks in [('independent',[k for k in LOW if f'independent_loss2_{k}' in rows[0]]),('both',BOTH)]:
        for k in ranks:
            err2=np.array([d[f'{method}_loss2_{k}'] for d in rows])
            rec=dict(method=method,k=k,n_layers=len(rows),sum_energy=mass.sum())
            for weighting,ww in [('equal',np.ones_like(mass)),('weighted',mass)]:
                val=np.average(err2,weights=ww)
                assert 0<=val<=1+1e-10
                rec[weighting+'_error']=math.sqrt(val)
                rec[weighting+'_energy']=1-val
                if method=='both':
                    # Concatenation lower bound, summed by group under the same objective.
                    # Apply the max per group when aggregating this bound in the caller.
                    loss_in=np.average([1-d[f'input_E{k}'] for d in rows],weights=ww)
                    loss_out=np.average([1-d[f'output_E{k}'] for d in rows],weights=ww)
                    assert val+1e-9>=max(loss_in,loss_out)
                    rec[weighting+'_input_energy']=1-loss_in
                    rec[weighting+'_output_energy']=1-loss_out
            w='weighted' if basis=='raw' else 'equal'
            rec['error']=rec[w+'_error']
            rec['energy']=rec[w+'_energy']
            if method=='both':
                rec['lower_bound']=math.sqrt(max(0.,1-min(rec[w+'_input_energy'],rec[w+'_output_energy'])))
                rec['input_energy']=rec[w+'_input_energy']
                rec['output_energy']=rec[w+'_output_energy']
            records.append(rec)
    return records


def paired_means(pair_rows):
    groups=defaultdict(list)
    for z in pair_rows:
        groups['all'].append(z)
        groups[z['relation']].append(z)
        if z['relation']=='cross_family':
            groups[z['family_i']+'_vs_'+z['family_j']].append(z)
        else:
            groups['same_family'].append(z)
        if z['relation']!='adjacent':
            groups['all_except_adjacent'].append(z)
        if z['close_pair']:
            groups['close_pair'].append(z)
        else:
            groups['well_separated'].append(z)
    keys=['input_abs','output_abs','rank1_abs','rank1_signed','full_cosine']+[f'{side}_sub{k}' for k in COS for side in ['in','out'] if f'{side}_sub{k}' in pair_rows[0]]
    for rel,rows in groups.items():
        out=dict(relation=rel,n_pairs=len(rows))
        w=np.array([r['energy_weight'] for r in rows])
        for key in keys:
            a=np.array([r[key] for r in rows])
            ok=np.isfinite(a)&(w>EPS**2)
            out[key]=a[ok].mean() if ok.any() else np.nan
            out['weighted_'+key]=np.average(a[ok],weights=w[ok]) if ok.any() else np.nan
        yield out


def compute(batch,seed,rank,refresh=False):
    method=f'lora{rank}'
    base=PROJECT/'save'/BATCHES[batch]
    out=ROOT/'results'/batch/('joint' if rank==16 else 'joint_lora1')/f'seed{seed}'
    out.mkdir(exist_ok=True,parents=True)
    print('Processing',batch,method,seed,flush=True)
    summary=read(base/'summary.json')
    run,cfg,ar,cp=best(base,summary,seed,'A__'+method)
    tr_run,trcfg,tr,tc=best(base,summary,seed,'A__shared_private_grouped_uv')
    assert trcfg['sharing']=='ffn_cross' and trcfg['method']=='matrix_tr'
    assert cfg['tasks']==trcfg['tasks']==['cwru-v2','cmapss-v2','psm-old' if batch=='010' else 'tep']
    assert sha(run/'validation_manifest.json')==sha(tr_run/'validation_manifest.json')
    info=dict(batch=batch,seed=seed,rank=rank,tr4_grouping=tc,tasks=cfg['tasks'],eps=EPS,near_tie=GAP,
              algorithm_sha=sha(Path(__file__)),runtime=sha(base/'runtime/trcore/adapters.py'),
              sources={f'{role}_{file}':sha(d/file) for d,role in [(run,method),(tr_run,'tr4')]
                       for file in ('adapter_groups.json','config.json')})
    info[method]=cp
    complete=out/'audit.json'
    if complete.exists() and not refresh:
        prev=read(complete)
        if all(prev.get(k)==v for k,v in info.items()) and all((out/f).is_file() and sha(out/f)==h for f,h in prev['files'].items()):
            print('Reusing complete seed',batch,seed,flush=True)
            return
    if complete.exists():
        complete.unlink()
    start=time.time()
    with torch.inference_mode():
        layers,groups=extract(base,cfg,run,ar,tr,info)
    tables=defaultdict(list)
    tables['sites']=layers
    comp,cos={},{}
    check=defaultdict(float)
    for strategy,parts in groups.items():
        for key,group in parts.items():
            ident=dict(strategy=strategy,group=key,layers=len(group),projection=group[0].projection,
                       d_in=group[0].u.shape[0],d_out=group[0].v.shape[0])
            members=tuple(z.path for z in group)
            for i,z in enumerate(group):
                tables['membership'].append(dict(**ident,index=i+1,module=z.path,family=z.family,depth=z.depth))
            if members not in cos:
                cos[members]=similarity(group)
            for row in cos[members]:
                tables['pairs'].append(dict(**ident,**row))
            for row in paired_means(cos[members]):
                tables['similarity'].append(dict(**ident,**row))
            for basis in ['raw','unit']:
                ck=(members,basis)
                if ck not in comp:
                    comp[ck]=group_stats(group,basis,test=True)
                curves,spectra,detail,accuracy=comp[ck]
                for key2,z in accuracy.items():
                    check[key2]=max(check[key2],z)
                ids=dict(**ident,basis=basis)
                for tab,rows in [('joint',curves),('spectra',spectra),('projection_sites',detail),
                                 ('reconstruction',reconstruction(detail,basis))]:
                    tables[tab].extend({**ids,**r} for r in rows)
        for basis in ('raw','unit'):
            allrows=[r for r in tables['projection_sites'] if r['strategy']==strategy and r['basis']==basis]
            assert len(allrows)==192 and len(set(r['module'] for r in allrows))==192
            # Families that are merged by each policy, to isolate each sharing decision.
            subsets={'all':allrows,'ffn':[r for r in allrows if r['projection'] in ('wi','wo')],
                     'attention':[r for r in allrows if r['projection'] in ('q','k','v','o')],
                     'self_attention':[r for r in allrows if r['family'].endswith('self_attn')],
                     'cross_attention':[r for r in allrows if r['family'].endswith('cross_attn')]}
            for proj in ('q','k','v','o','wi','wo'):
                subsets[proj]=[r for r in allrows if r['projection']==proj]
            for subset,rows in subsets.items():
                for row in reconstruction(rows,basis):
                    # A subset cutting through a joined group lacks this independent lower bound.
                    if row['method']=='both':
                        subset_groups={r['group'] for r in rows}
                        sub=[r for r in tables['reconstruction'] if r['strategy']==strategy and r['basis']==basis
                             and r['method']=='both' and r['k']==row['k'] and r['group'] in subset_groups]
                        if sum(r['layers'] for r in sub)==len(rows):
                            weights=[r['sum_energy'] if basis=='raw' else r['n_layers'] for r in sub]
                            row['lower_bound']=np.sqrt(np.average([r['lower_bound']**2 for r in sub],weights=weights))
                        else:
                            row['lower_bound']=None
                    tables['policies'].append(dict(strategy=strategy,basis=basis,subset=subset,**row))
    info['numerical'].update(check)
    info.update(joint_spectra=len(tables['joint']),unique_spectra=2*len(comp),
                near_zero_joint_sv_including_repeated_groups=int(sum(r['near_zero_sv'] for r in tables['joint'])),
                group_counts=STRATEGIES,projections=len(tables['projection_sites']),pairs=len(tables['pairs']))
    assert len(tables['joint'])==sum(STRATEGIES.values())*4
    for name,rows in tables.items():
        save_csv(out/f'{name}.csv',[dict(batch=batch,seed=seed,rank=rank,**row) for row in rows])
    info.update(files={f'{n}.csv':sha(out/f'{n}.csv') for n in tables},elapsed_seconds=time.time()-start)
    save_json(complete,info)
    print('Verified',batch,seed,round(info['elapsed_seconds'],1),'s; zero',info['layer_zero'],
          'near tie',info['close_top2'],'errors',info['numerical'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',choices=BATCHES,required=True)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--ranks',nargs='+',type=int,choices=(1,16),default=(1,16))
    p.add_argument('--refresh',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(PROJECT/'save'/BATCHES[args.batch]/'runtime'))
    for rank in args.ranks:
        for seed in args.seeds:
            compute(args.batch,seed,rank,args.refresh)
