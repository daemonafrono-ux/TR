"""Check final artifacts, seed identities, source hashes, independent equivalences and links."""
from pathlib import Path
import hashlib,json,os,re,subprocess
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
import pandas as pd
from PIL import Image
D=Path(__file__).resolve().parents[1]
def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def csv(p,n=None):
    z=pd.read_csv(p)
    if n is not None:
        assert len(z)==n,(p,n,len(z))
    return z
S={7,42,3407,2025}
check={'complete':True,'checkpoints':0,'links':0,'tr_positions':0,'lora_positions':0,'joint_seeds':0}
for b in ['010','012']:
    r=D/'results'/b
    t=r/'tr_weights'
    inv=csv(r/'inventory'/'checkpoints.csv',12).set_index(['seed','method'])
    train=csv(t/'checkpoints.csv',12)
    assert set(train.seed)==S
    for z in train.itertuples():
        v=inv.loc[(z.seed,z.method)]
        assert v.checkpoint_sha256==z.sha256==sha(z.checkpoint)
        assert sha(Path(z.checkpoint).parents[1]/'config.json')==v.config_sha256==z.config_sha256
        assert z.epoch==v.epoch and z.step==v.step
        check['checkpoints']+=1
    a=csv(t/'spectra.csv',3840)
    assert a.groupby(['seed','task','method']).site.nunique().eq(192).all()
    assert (a.num_rank==a['bound']).all() and (a.fro>0).all()
    assert (a.r90<=a.r95).all() and (a.r95<=a.r99).all()
    assert (a[['e1','e2','e4','e8','e12','e16']].to_numpy()[:,1:]>=a[['e1','e2','e4','e8','e12','e16']].to_numpy()[:,:-1]-1e-12).all()
    check['tr_positions']+=int((a.method=='TR4').sum())
    check['lora_positions']+=int((a.method!='TR4').sum())
    p=csv(t/'contribution.csv',2304)
    assert ((p.raw_core_private_norm==0)==((p.task=='cmapss-v2')&p.group.isin(['decoder__self_attn__q','decoder__self_attn__k']))).all()
    csv(t/'pairs.csv',2304)
    csv(t/'cores.csv',7680)
    csv(t/'factors.csv',112)
    csv(t/'validation.csv',3840)
    for f in ['joint','joint_lora1']:
        for seed in S:
            sub=r/f/f'seed{seed}'
            meta=read(sub/'audit.json')
            for k,v in meta['files'].items():
                assert sha(sub/k)==v
            check['joint_seeds']+=1
            z=csv(sub/'joint.csv',184)
            assert (z.R90<=z.R95).all() and (z.R95<=z.R99).all()
            assert csv(sub/'membership.csv',768).groupby('strategy').module.nunique().eq(192).all()
c=D/'results'/'capacity'
u=csv(c/'wide_groups.csv',16192)
assert (u.fixed_layer16<=u.upper_bound+1e-9).all()
w=csv(c/'wide_seed.csv',1408)
assert w.sort_values('k').groupby(['batch','method','strategy','basis','seed']).dual_energy.diff().dropna().min()>-1e-10
g=csv(c/'group_seed.csv')
assert (g.fixed_three<=g.upper_bound+1e-9).all()
z=csv(c/'dimensions_seed.csv',672)
assert z.query("method=='LoRA1' and layers==12").dual_energy.min()>1-1e-10
assert z.query('method=="TR4"').dual_energy.min()>1-1e-10
assert csv(c/'selection_seed.csv',320).trainable.max()<=427776
cross=csv(c/'crosscheck.csv',12)
check.update(check_values=int(cross['values'].sum()),max_diff=cross.max_abs_error.max())
assert check['max_diff']<1e-11
read(D/'summary.json')
pdfs=list((D/'figures').rglob('*.pdf'))
assert len(pdfs)==len(list((D/'figures').rglob('*.png')))==55
for p in pdfs:
    with Image.open(p.with_suffix('.png')) as im:
        im.verify()
    assert len(subprocess.check_output(['pdfimages','-list',str(p)]).splitlines())==2,p
check['figure_pairs']=len(pdfs)
for p in D.glob('*.md'):
    for ref in re.findall(r'\]\(([^)\n]+)\)',p.read_text()):
        if ref.startswith(('http','#')): continue
        assert (D/ref).exists() or ref=='verification.json',(p,ref)
        check['links']+=1
assert not list(D.rglob('infer.py')) and not list(D.rglob('inference'))
check['scripts']={str(p.relative_to(D)):sha(p) for p in [D/'run_all.sh',*sorted((D/'scripts').glob('*.py'))]}
(D/'verification.json').write_text(json.dumps(check,indent=2)+'\n')
print('PASS', {k:v for k,v in check.items() if k!='scripts'})
