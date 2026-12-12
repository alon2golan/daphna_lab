"""Fingerprint portable SimCLR geometry and exact audit inputs for source-isolated computation."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
import torch
from torch.nn.functional import normalize

ROOT=Path(__file__).resolve().parent
FRESH=ROOT.parent/'prototype_asymmetric_20261211/fresh_simclr'
sys.path.insert(0,str(FRESH))
import measure
import diffuse as replay


def main():
    train,test,truth,eligible,order,observed=measure.inputs()
    data=Path('/private/tmp/peer-gate-fresh-20261212');data.mkdir(exist_ok=True)
    cache=Path('/private/tmp/prototype-prior-diffusion-20261212'); d=measure.DATA
    files={f.name:f for f in cache.iterdir() if f.name.endswith(('.npy','.npz'))}
    files.update({f.name:f for f in [measure.CACHE/'graph.npz',measure.CACHE/'test_nearest.npz',d/'eligible_rows.npy',d/'train_targets.npy',d/'test_targets.npy',d/'orders/maxherding.npy']})
    for key in ('clean','human'):
        files['official_'+key+'.npy']=measure.SOURCE/'human'/f'{key}.npy'
    for case,(draw,pin,_) in observed.items():
        p=d/f'observed_{case}_{draw}.npy';assert measure.digest(p)==pin;files[p.name]=p
    for name,p in files.items():
        out=data/name
        if not out.exists():out.symlink_to(p.resolve())
        assert out.resolve()==p.resolve()
    torch.set_num_threads(3)
    z=normalize(torch.tensor(np.asarray(train),dtype=torch.float32),dim=1)
    vals,idx=replay.diffusion.neighbors(z,z,True)
    raw=sparse.csr_matrix((vals.ravel(),idx.ravel(),np.arange(0,vals.size+1,50)),shape=(len(z),len(z)))
    w=raw+raw.T;ds=sparse.diags(1/np.sqrt(np.asarray(w.sum(1)).ravel()));S=(ds@w@ds).tocsr()
    delta=sparse.load_npz(data/'symmetric.npz')-S
    assert np.max(np.abs(delta.data),initial=0)<2e-7 and not raw.diagonal().any()
    row_normalized=raw.multiply(1/np.asarray(raw.sum(1))).tocsr();sparse.save_npz(data/'train_extension.npz',row_normalized,compressed=False)
    info=dict(files={p.name:measure.digest(p) for p in data.iterdir() if p.suffix in ('.npz','.npy')},cases={c:[draw,pin] for c,(draw,pin,_) in observed.items()},
        reconstruction=measure.digest(measure.PORTABLE/'manifest.json'),test_count=len(truth),train_count=len(eligible))
    assert len(order)==1400 and len(test)==len(truth)==10000
    (data/'manifest.json').write_text(json.dumps(info,indent=2)+'\n');(ROOT/'portable_manifest.json').write_text((data/'manifest.json').read_text())

if __name__=='__main__':main()
