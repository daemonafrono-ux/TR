#!/usr/bin/env python3
"""Reconstruct frozen A checkpoints on CPU, with seed/method-level resumability.

Each subprocess imports exactly one archived runtime. This script never trains, calls
test-set inference or writes to any source experiment. See tr_weights_report.py for
aggregation by training seed, graphics and detailed diagnostics.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                  TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

D = Path(__file__).resolve().parents[1]
PROJECT = D.parents[1]
SEEDS = (7, 42, 3407, 2025)
SOURCES = {"010": "010_DataV2_NoES100_EqualRel_AC_4seeds", "012": "012_TEP_NoES100_EqualRel_A_4seeds"}
METHODS = {"TR4": "A__shared_private_grouped_uv", "LoRA1": "A__lora1", "LoRA16": "A__lora16"}
TASKS = {k: ["cwru-v2", "cmapss-v2", v] for k, v in (("010", "psm-old"), ("012", "tep"))}
ATOL = 1e-12
KS = [1,2,4,8,12,16]
torch.set_num_threads(1)


def read(file):
    return Path(file).read_text(encoding="utf-8")


def obj(file):
    return json.loads(read(file))


def sha(file):
    with Path(file).open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, float_format="%.17g")
    tmp.replace(path)


def write(data, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def norm(x):
    return float(np.linalg.norm(x))


def ratio(x, y):
    return float(x / y) if y > ATOL else np.nan


def cosine(x, y):
    a, b = norm(x), norm(y)
    if min(a, b) <= ATOL:
        return np.nan
    return float(np.clip(np.vdot(x,y).real / (a*b), -1., 1.))


def qr(x):
    return np.linalg.qr(x, mode="reduced")


def relerr(a, b):
    return norm(a-b) / max(norm(b), ATOL)


def spectrum(x, shape=None):
    """Statistics of the actual matrix or of its orthogonal low-dimensional image."""
    s = np.linalg.svd(x, compute_uv=False)
    assert np.isfinite(s).all()
    threshold = max(ATOL, np.finfo(np.float64).eps * max(shape or x.shape) * s[0])
    n = norm(s)
    stats = dict(fro=n, energy=n*n, bound=len(s), sigma_min=s[-1], sigma_max=s[0],
                 num_rank=int((s>threshold).sum()), n_near_sigma=int((s<=threshold).sum()),
                 n_tiny_sigma=int((s<=max(threshold,1e-6*s[0])).sum()), zero=int(n<=ATOL))
    stats.update({f"s{j+1:02}": v for j, v in enumerate(s)})
    if n <= ATOL:
        stats.update({f"e{k}": np.nan for k in KS})
        stats.update({f"r{k}": np.nan for k in (90,95,99)})
        stats.update(stable_rank=np.nan, effective_rank=np.nan)
        return stats
    p = (s/n)**2
    c = np.minimum(p.cumsum(),1.)
    c[-1] = 1.
    stats.update({f"e{k}": c[min(k,len(c))-1] for k in KS})
    stats.update({f"r{k}": int(np.searchsorted(c,k/100)+1) for k in (90,95,99)})
    q = p[p>0]
    stats.update(stable_rank=1./p[0], effective_rank=float(np.exp(-(q*np.log(q)).sum())))
    return stats


def parts(shared, private):
    e = shared+private
    ns, npv, ne = norm(shared), norm(private), norm(e)
    dot = float(np.vdot(shared,private))
    cs = cosine(shared, private)
    return dict(shared_norm=ns, private_norm=npv, effective_norm=ne,
                private_ratio=ratio(npv,ne), shared_ratio=ratio(ns,ne), dot=dot, cos=cs,
                opposing=float(cs<0) if np.isfinite(cs) else np.nan,
                shrinks=float(ne < ns-ATOL), cancellation=ratio(-2*dot,ns**2+npv**2) if max(ns,npv)>1e-6 else (
                    -2*dot/(ns**2+npv**2) if max(ns,npv)>ATOL else np.nan))


def compare(a, b):
    x,y=norm(a),norm(b)
    return dict(cos=cosine(a,b), dot=float(np.vdot(a,b)), left_sq=x*x, right_sq=y*y,
                relative_diff=ratio(norm(a-b), np.hypot(x,y)))


def pref(name, row):
    return {f"{name}_{k}":v for k,v in row.items()}


def site_meta(g, member):
    path=member["module"]
    stack, _, block, _, _, role, proj=path.split(".")
    kind={"SelfAttention":"self_attn", "EncDecAttention":"cross_attn", "DenseReluDense":"ffn"}[role]
    module=stack+"__"+kind
    expect=(module if kind!="ffn" else "ffn")+"__"+proj
    depth=int(block)+1
    assert expect==g["name"] and 1<=depth<=12
    return dict(group=g["name"], layer=int(member["index"]), site=path, stack=stack,
                module=module, kind=kind, projection=proj, depth=depth, depth_bin=("1-4","5-8","9-12")[(depth-1)//4],
                d_in=g["in_features"], d_out=g["out_features"])


def lora(model, groups, cfg):
    specs,checks=[],[]
    rank=cfg.lora_rank
    rng=np.random.default_rng(cfg.seed)
    pathset={m["module"] for g in groups for m in g["members"]}
    assert set(model.adapter_report["sites"])==pathset and len(pathset)==192
    for g in groups:
        for member in g["members"]:
            site=site_meta(g,member)
            layer=model.base.get_submodule(site["site"])
            assert layer.r["default"]==rank and not layer.fan_in_fan_out and not layer.merged
            assert layer.scaling["default"]==cfg.lora_alpha/rank
            A = layer.lora_A["default"].weight.double().numpy()
            B = layer.lora_B["default"].weight.double().numpy()
            scale=float(layer.scaling["default"])
            assert A.shape==(rank,site['d_in']) and B.shape==(site['d_out'],rank)
            # Native PEFT delta has storage orientation [out,in]. Use [in,out].
            X, Y = A.T, B
            qa,ra = qr(X)
            qb,rb = qr(Y)
            z = scale*ra@rb.T
            left,svals,right=np.linalg.svd(z, full_matrices=False)
            full=(left*svals)@right
            err_svd=relerr(full,z)
            x=rng.standard_normal((3,site['d_in'])).astype('float32')
            x_tensor=torch.from_numpy(x)
            # Only the local adapter branch is evaluated, without the frozen base.
            x_drop=layer.lora_dropout["default"](x_tensor)
            branch=layer.lora_B["default"](layer.lora_A["default"](x_drop))*scale
            image=((x@qa)@full)@qb.T
            err32=relerr(branch.double().numpy(),image)
            err64=relerr((x@X)@Y.T*scale,image)
            assert err_svd<1e-12 and err32<1e-4 and err64<1e-10
            err=np.nan
            if member["index"]==0:
                dense = layer.get_delta_weight("default").double().numpy().T
                err=relerr(qa@full@qb.T, dense)
                assert err < 2e-6, (site,err)
            checks.append(dict(**site,task="all",peft_rel_error=err,full_svd_rel_error=err_svd,
                               fp32_lora_branch_rel_error=err32,fp64_lora_branch_rel_error=err64))
            specs.append(dict(**site, task="all", scale=scale, **spectrum(z,(site["d_in"],site["d_out"]))))
    return {"spectra":specs, "validation":checks}


def tr(model, groups, cfg):
    assert cfg.compute=="grouped_uv" and cfg.layer_routing=="shared_private"
    assert cfg.tr_rank==4 and cfg.sharing=="ffn_cross"
    assert len(groups)==14 and sum(len(g["members"]) for g in groups)==192
    sf=float(cfg.tr_scale)
    assert sf==model.adapter_report["scaling"]
    rng=np.random.default_rng(cfg.seed)
    rows={k:[] for k in ("spectra","factors","cores","contribution","pairs","validation")}
    for g in groups:
        name=g["name"]
        grp=model.base.tr_groups[name]
        assert type(grp.layer_router).__name__=="SharedPrivateLayerRouter"
        assert not grp.training and not grp.layer_router.training
        r=cfg.tr_rank
        rr=r**2
        # Split indices are b,c for inputs and a,c for outputs.
        gin=grp.g_in.double().numpy()
        gout=grp.g_out.double().numpy()
        U=gin.transpose(1,0,2).reshape(g['in_features'],rr)
        V=gout.transpose(2,0,1).reshape(rr,g['out_features'])
        assert np.array_equal(U,grp.input_factor().double().numpy())
        assert np.array_equal(V,grp.output_factor().double().numpy())
        QU,RU=qr(U)
        QV,RV=qr(V.T)
        for label,arr in (("input",U),("output",V)):
            rows["factors"].append(dict(group=name, layers=g['layers'], factor=label,
                projection=name.split('__')[-1], rows=arr.shape[0], cols=arr.shape[1], **spectrum(arr)))

        def middle(C):
            return np.kron(C.T,np.eye(r))

        def project(C):
            return sf*RU@middle(C)@RV.T

        # One exact image per layer and task, with no large matrix materialization.
        per_layer={}
        for member in g["members"]:
            i=member["index"]
            site=site_meta(g,member)
            shared=grp.g_layer[:,i,:].double().numpy()
            sw=project(shared)
            rows["cores"].append(dict(**site, task="shared", component="shared",**spectrum(shared)))
            parts_for_task={}
            for t in cfg.tasks:
                logit=float(grp.layer_router.gate_logits[t][i])
                gate=1/(1+np.exp(-logit))
                raw=grp.layer_router.delta_layers[t][:,i,:].double().numpy()
                private=gate*raw
                effective=shared+private
                ew=project(effective)
                pw=project(private)
                assert np.allclose(ew,sw+pw,atol=1e-12,rtol=1e-12)
                parts_for_task[t]=dict(core=effective,core_private=private,weight=ew,weight_private=pw,
                                        gate=gate,logit=logit,raw=raw)
            per_layer[i]=parts_for_task
            core_mean=np.mean([v['core'] for v in parts_for_task.values()],axis=0)
            w_mean=project(core_mean)
            for t,a in parts_for_task.items():
                core=a["core"]
                wc=a['weight']
                rows["spectra"].append(dict(**site,task=t,scale=sf,**spectrum(wc,(site["d_in"],site["d_out"]))))
                for part,C in (("effective",core),("private_gated",a["core_private"]),("private_raw",a["raw"])):
                    rows['cores'].append(dict(**site,task=t,component=part,**spectrum(C)))
                rows["contribution"].append(dict(**site,task=t,gate=a['gate'],logit=a['logit'],
                      raw_core_private_norm=norm(a['raw']),raw_weight_private_norm=norm(project(a['raw'])),
                      **pref("core",parts(shared,a["core_private"])),**pref("weight",parts(sw,a["weight_private"])),
                      core_vs_average=ratio(norm(core-core_mean),norm(core)),
                      weight_vs_average=ratio(norm(wc-w_mean),norm(wc)),
                      weight_vs_gate05=ratio(norm((.5-a['gate'])*project(a['raw'])),norm(wc)),
                      core_vs_gate05=ratio(norm((.5-a['gate'])*a['raw']),norm(core))))
            for j,task1 in enumerate(cfg.tasks):
                for task2 in cfg.tasks[j+1:]:
                    one,two=parts_for_task[task1],parts_for_task[task2]
                    vals={}
                    for space in ("core","weight","core_private","weight_private"):
                        vals.update(pref(space,compare(one[space],two[space])))
                    rows["pairs"].append(dict(**site,task_1=task1,task_2=task2,
                         pair=task1+" / "+task2,**vals))

        inputs=rng.standard_normal((3,g['in_features'])).astype('float32')
        X=inputs.astype('float64')
        original={}
        for task in cfg.tasks:
            with model.execution.scope(task):
                for member in g['members']:
                    i=member['index']
                    ad=model.base.get_submodule(member["module"]).adapter
                    assert ad.group is grp and ad.index==i and ad.scale==sf and not ad.training
                    original[task,i]=ad(torch.from_numpy(inputs)).double().numpy()
        # Double only the in-memory TR module for a second high-precision forward check.
        grp.double()
        for task in cfg.tasks:
            with model.execution.scope(task):
                for member in g['members']:
                    i=member['index']
                    ad=model.base.get_submodule(member["module"]).adapter
                    actual=ad(torch.from_numpy(X)).numpy()
                    C=per_layer[i][task]['core']
                    z=per_layer[i][task]['weight']
                    y=(X@QU)@z@QV.T
                    e32=relerr(original[task,i],y)
                    e64=relerr(actual,y)
                    c_err=relerr(grp.layer_slice(i,task).numpy(),C)
                    # Direct dense contraction once per group and task.
                    dense_err=np.nan
                    if i==0:
                        dense=sf*np.einsum('ab,bic,coa->io',C,gin,gout,optimize=True)
                        dense_err=relerr(QU@z@QV.T,dense)
                        assert dense_err<1e-11
                    assert e32<1e-4 and e64<1e-10 and c_err<1e-12,(name,task,i,e32,e64,c_err)
                    rows['validation'].append(dict(**site_meta(g,member),task=task,
                        fp32_forward_rel_error=e32,fp64_forward_rel_error=e64,
                        fp64_core_rel_error=c_err,fp64_dense_rel_error=dense_err))
    return rows


def load_meta(batch, p, method, row):
    cfg=obj(p/'config.json')
    best=obj(p/'checkpoints/index.json')['best']
    assert cfg['output_mode']=='numeric_expectation' and cfg['tasks']==TASKS[batch]
    assert cfg['name']==row['method']==METHODS[method] and cfg['seed']==row['seed']
    assert best==obj(p/'test_metrics.json')['checkpoint']==obj(p/'experiment_summary.json')['best_checkpoint']
    logs=[json.loads(z) for z in read(p/'eval_metrics.jsonl').splitlines()]
    val=min(logs,key=lambda v:(v['selection_score'],v['step']))
    assert len(logs)==100 and best['epoch']==val['epoch']==row['best_epoch'] and best['score']==val['selection_score']
    assert best['step']==val['step'] and not cfg['teacher']
    file=p/'checkpoints'/best['file']
    return cfg,best,file


def run_batch(batch,force):
    base=PROJECT/'save'/SOURCES[batch]
    runtime=base/'runtime'
    sys.path.insert(0,str(runtime))
    from trcore.config import Config
    from trcore.engine import model_fingerprint
    from trcore.model import load_model, dependency_info
    from trcore import adapters
    assert Path(adapters.__file__).samefile(runtime/'trcore/adapters.py')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    plan=obj(base/'group_config.json')
    verify={k:sha(runtime/k) for k in plan['runtime_sha256']}
    assert verify==plan['runtime_sha256']
    assert dependency_info()==plan['library_versions']
    outputs=D/'results'/batch/'tr_weights'
    outputs.mkdir(parents=True,exist_ok=True)
    src=obj(base/'summary.json')['runs']
    checks=[]
    tables={}
    fingerprint=None
    for seed in SEEDS:
        groups=None
        for method,key in METHODS.items():
            tic=time.time()
            found=[r for r in src if r['seed']==seed and r['method']==key]
            assert len(found)==1
            row=found[0]
            p=Path(row['run_dir'])
            assert p.parent==base/f'seed{seed}'
            cfg,best,pt=load_meta(batch,p,method,row)
            report=obj(p/'adapter_groups.json')
            if method=='TR4':
                groups=report['groups']
            config=Config(**cfg)
            config.device='cpu'
            config.gpu=None
            if fingerprint is None:
                fingerprint=model_fingerprint(config)
            assert fingerprint==obj(p/'backbone_sha256.json')==plan['backbone_sha256']
            assert obj(p/'dependencies.json')==plan['library_versions']
            hashes=obj(p/'source_hashes.json')
            assert all(verify[k]==hashes[k] for k in hashes if k.startswith('trcore/') or k=='train.py')
            audit=dict(batch=batch,seed=seed,method=method,checkpoint=str(pt),epoch=best['epoch'],
                       step=best['step'],score=best['score'],sha256=sha(pt),config_sha256=sha(p/'config.json'),
                       adapter_sha256=sha(p/'adapter_groups.json'),source_sha256=sha(p/'source_hashes.json'),
                       trainable=row['trainable_parameters'],script_sha256=sha(Path(__file__)),
                       scale=(cfg['tr_scale'] if method=='TR4' else cfg['lora_alpha']/cfg['lora_rank']))
            cache=outputs/'raw'/str(seed)/method
            cache.mkdir(parents=True,exist_ok=True)
            done=cache/'done.json'
            stored=obj(done) if done.is_file() else {}
            if (force or stored.get('audit')!=audit or not stored.get('files')
                    or any(not (cache/k).is_file() or sha(cache/k)!=v for k,v in stored.get('files',{}).items())):
                torch.random.default_generator.manual_seed(seed)
                sd=torch.load(pt,map_location='cpu',weights_only=True)
                assert sd['epoch']==best['epoch'] and sd['selection_score']==best['score'] and sd['step']==best['step']
                assert all(torch.isfinite(p0).all() for p0 in sd['parameters'].values())
                model,tokenizer=load_model(config,sd['parameters']['ts_projection.weight'].shape[1])
                model.eval()
                assert not model.base.lm_head.weight.requires_grad and model.regression_head is None
                assert model.parameter_report()==obj(p/'parameters.json') and model.adapter_report==report
                model.load_trainable_state(sd['parameters'])
                assert all(not module.training for module in model.modules())
                with torch.inference_mode():
                    result=tr(model,groups,config) if method=='TR4' else lora(model,groups,config)
                files={}
                for name,values in result.items():
                    df=pd.DataFrame(values)
                    for name0,val in reversed(list(dict(batch=batch,seed=seed,method=method).items())):
                        df.insert(0,name0,val)
                    out=cache/(name+'.csv')
                    write_csv(df,out)
                    files[out.name]=sha(out)
                write({'audit':audit,'files':files},done)
                del model,sd,tokenizer,result
                gc.collect()
                msg='computed'
            else:
                msg='verified cache'
            checks.append(audit)
            for k in obj(done)['files']:
                tables.setdefault(Path(k).stem,[]).append(pd.read_csv(cache/k,dtype={'batch':str},float_precision='round_trip'))
            print(batch,seed,method,best['epoch'],msg,'%.2fs'%(time.time()-tic),flush=True)
    write_csv(pd.DataFrame(checks),outputs/'checkpoints.csv')
    expected={'spectra':3840,'cores':7680,'factors':112,'pairs':2304,'contribution':2304,'validation':3840}
    assert set(tables)==set(expected)
    for name,frames in tables.items():
        table=pd.concat(frames,ignore_index=True)
        assert len(table)==expected[name],(name,len(table),expected[name])
        write_csv(table,outputs/(name+'.csv'))
    print(batch,'all checks passed',expected,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',choices=list(SOURCES))
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    if args.batch:
        run_batch(args.batch,args.force)
    else:
        for batch in SOURCES:
            subprocess.run([sys.executable,'-Bu',str(Path(__file__).absolute()),'--batch',batch]
                           +(['--force'] if args.force else []),check=True)


if __name__=='__main__':
    main()
