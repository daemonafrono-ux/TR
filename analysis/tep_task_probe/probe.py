"""Read-only class geometry in the existing 013 TEP representation. No model calls."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[1]/'data'/'013_full_tep'/'tep'
with (root/'windows.csv').open(encoding='utf8') as handle:
    meta=list(csv.DictReader(handle))
counts={k:dict(sorted(Counter(int(a['faultNumber']) for a in meta if a['split']==k).items())) for k in ['train','validation','test']}
for part,n in zip(counts,[320,80,50]):
    assert counts[part]=={0:20*n, **dict.fromkeys(range(1,21),n)}
train=[a for a in meta if a['split']=='train']
idx,label,group=np.array([[int(a[k]) for a in train] for k in ['index','faultNumber','simulationRun']])
assert len(set(idx))==12800 and len(set(group))==400
assert np.array_equal(np.load(root/'y_train.npy',mmap_mode='r')[idx],label>0)
X=np.load(root/'x_train.npy',mmap_mode='r')[idx].astype(np.float64)
assert X.shape==(12800,30,28) and np.isfinite(X).all()
def centroids(z,classes):
    M=np.stack([z[classes==i].mean(axis=0) for i in range(21)])
    return M-M.mean(axis=0)
def profile(c):
    s=np.linalg.svd(c,compute_uv=False)
    e=np.cumsum(s*s)/(s@s)
    return {**{f'E{k}':float(e[k-1]) for k in [1,2,4,8,12,16]},
            **{f'R{k}':int(np.searchsorted(e,k/100)+1) for k in [90,95,99]}}
def norm_fit(z,standardize):
    return (z.mean(0),np.maximum(z.std(0),1e-10)) if standardize else (0.,1.)
seeds=[7,42,3407,2025]
result={}
details=[]
for name,x in [('mean',X.mean(1)),('mean_std',np.c_[X.mean(1),X.std(1)]),('flat',X.reshape(len(X),-1))]:
    for standardize in (False, True):
        key=name+('_scaled' if standardize else '')
        mu,std=norm_fit(x,standardize)
        result[key]=profile(centroids((x-mu)/std,label))
        for seed in seeds:
            half=np.isin(group,np.random.default_rng(seed).permutation(np.unique(group))[:200])
            for direction,mask in [('A_to_B',half),('B_to_A',~half)]:
                mu,std=norm_fit(x[mask],standardize)
                a=centroids((x[mask]-mu)/std,label[mask])
                b=centroids((x[~mask]-mu)/std,label[~mask])
                vt=np.linalg.svd(a,full_matrices=False)[2]
                e={f'E{k}':float(np.square(b@vt[:k].T).sum()/np.square(b).sum()) for k in [1,2,4,8,12,16]}
                details.append(dict(representation=key,seed=seed,direction=direction,**e))
        rows=[r for r in details if r['representation']==key]
        result[key]['split_means']={k:float(np.mean([r[k] for r in rows])) for k in e}
with (out/'split_checks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=details[0]);w.writeheader();w.writerows(details)
(out/'probe.json').write_text(json.dumps(dict(counts=counts,train_only=True,source=str(root),
    manifest_sha256=hashlib.sha256((root/'windows.csv').read_bytes()).hexdigest(),profiles=result),indent=2)+'\n')
for k,r in result.items():
    print(k, 'train E1 E4 R95',round(r['E1'],5),round(r['E4'],5),r['R95'],'split E1 E4',round(r['split_means']['E1'],5),round(r['split_means']['E4'],5))
