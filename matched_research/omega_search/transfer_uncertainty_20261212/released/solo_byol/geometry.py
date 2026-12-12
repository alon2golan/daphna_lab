"""Exact eligible geometry and unit-weight released cold batch on solo-learn CIFAR-100 BYOL."""
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
CACHE=Path('/private/tmp/released-transfer-cpu-20261212'); DATA=Path('/private/tmp/local-bank-recovery-20261212/byol')
AUTHORS=CACHE/'authors';INIT=(0,100,35000)


def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def definition(path,name):
    source=path.read_text();obj=next(n for n in ast.parse(source).body if getattr(n,'name','')==name)
    return ast.get_source_segment(source,obj)


def count():
    path=AUTHORS/'io.py';assert file_sha(path)=='c10a2c4a1bc96f2c14481af6c38c4b868f7009e80525f7a30919167ee78636b1'
    ns={};exec(compile(definition(path,'compute_cand_size'),str(path),'exec'),ns);return ns['compute_cand_size']


def validated():
    base=ROOT.parents[2]/'local_bank_recovery_20261212/byol_manifest.json'
    manifest=json.loads(base.read_text());assert manifest==json.loads((DATA/'manifest.json').read_text())
    for tag,v in manifest['splits'].items():assert file_sha(DATA/f'{tag}.npy')==v['sha256']
    human=Path('/private/tmp/gv-local-simclr-20261211/human');y=np.load(DATA/'train_targets.npy')
    assert len(y)==50000;np.testing.assert_array_equal(np.load(human/'clean.npy'),y)
    np.testing.assert_array_equal(np.load(human/'human.npy'),np.load(DATA/'observed_cifar100n_0.npy'))
    ids=np.load(DATA/'eligible_rows.npy');val=np.load(DATA/'validation_rows.npy')
    np.testing.assert_array_equal(np.sort(np.r_[ids,val]),np.arange(50000));assert len(ids)==45000
    raw=np.load(DATA/'eligible.npy');allx=np.load(DATA/'train.npy',mmap_mode='r')
    np.testing.assert_array_equal(raw,allx[ids]);assert len(np.load(DATA/'test_targets.npy'))==10000
    return raw


def prepare():
    raw=validated();state=ROOT/'geometry.json'; CACHE.mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    # Exact released normalization (raw float32 array and Euclidean norm).
    raw=raw/np.linalg.norm(raw,axis=1,keepdims=True);x=torch.from_numpy(raw)
    rng=np.random.RandomState(0);can=rng.permutation(len(x))[:count()(*INIT)];assert len(can)==35000
    np.save(CACHE/'cold_candidates.npy',can)
    # Store the torch.cdist inputs of the unchanged published kernel rather than a compressed RBF.
    path=CACHE/'distances.npy';tmp=CACHE/'distances.pending.npy'
    if not path.exists():
        D=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(x),len(x)))
        for lo in range(0,len(x),128):
            hi=min(len(x),lo+128)
            dist=torch.cdist(x[lo:hi].unsqueeze(0),x.unsqueeze(0))[0];dist[torch.arange(hi-lo),torch.arange(lo,hi)]=0
            D[lo:hi]=dist.numpy()
            if lo%6400==0:print('eligible cdist',lo,flush=True)
        D.flush();del D;tmp.replace(path)
    z=np.load(DATA/'eligible.npy').astype(np.float64);z/=np.linalg.norm(z,axis=1,keepdims=True)
    near=np.empty((len(z),13),np.int32);dist=np.load(path,mmap_mode='r')
    for lo in range(0,len(z),64):
        hi=min(len(z),lo+64);x64=z[lo:hi]@z.T
        for row,sim in enumerate(x64,lo):
            sim[row]=-np.inf;cut=np.partition(sim,-13)[-13];above=np.flatnonzero(sim>cut);ties=np.flatnonzero(sim==cut)[:13-len(above)]
            ids=np.r_[above,ties];near[row]=ids[np.lexsort((ids,-sim[ids]))]
    assert not np.any(near==np.arange(len(z))[:,None]);np.save(CACHE/'neighbors.npy',near)
    use=can[:256];small=torch.cdist(x[use][None],x[use][None])[0].numpy();np.fill_diagonal(small,0)
    discrepancy=float(np.max(abs(small-dist[np.ix_(use,use)])))
    state.write_text(json.dumps(dict(eligible=len(z),native_dimension=raw.shape[1],train_feature_sha256=file_sha(DATA/'eligible.npy'),
        candidate_sha256=sha(can),neighbor_sha256=sha(near),distance_file_sha256=file_sha(path),small_release_distance_max_abs=discrepancy),indent=2)+'\n')
    print('eligible geometry verified',discrepancy,flush=True)


if __name__=='__main__':prepare()
