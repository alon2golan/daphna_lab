"""Verified fixed image banks. No classifier sees test labels while fitting."""
import hashlib,json
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
P=Path('/cs/labs/daphna/tomn/projects')
OLD=P/'neighbour_ablation_20261215'
BANKS=['byol','simclr','imagenet50']
CASES=['clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n']
TASKS=[(b,c) for c in CASES for b in BANKS if b!='imagenet50' or c!='cifar100n']
ENDPOINTS=list(range(2500,10001,500))
def read(path):return json.loads(Path(path).read_text())
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for row in iter(lambda:f.read(1<<22),b''):h.update(row)
    return h.hexdigest()
def arr(p,sha):
    assert digest(p)==sha,p
    return np.load(p,allow_pickle=False)
def checked(b):
    m=read(OLD/f'{b}.json')
    clean=np.load(Path(m['train']).with_name('train_targets.npy'))
    np.testing.assert_array_equal(clean,arr(*m['annotations']['clean']))
    if b!='imagenet50':
        np.testing.assert_array_equal(clean,np.load(m['human_clean']))
        assert len(clean)==50000 and digest(m['annotations']['cifar100n'][0])==m['human_hash']=='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'
    el=arr(Path(m['source'])/'inputs/eligible.npy',m['eligible_sha256'])
    return m,el
def archived(b,m):
    return arr(OLD/f'{b}.npz',m['input_hash'])['orders']
def save(p,**data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.pending.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(p)
def history(b,name):
    return ROOT/'orders'/b/(name+'.npz')
def get(b,name):
    return np.load(history(b,name))['ids']
def key(rows,y):
    h=hashlib.sha256()
    for v in (rows,y):
        a=np.ascontiguousarray(v,dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
