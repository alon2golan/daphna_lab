"""Reuse the pinned real eligible-only partition or fit exactly its spherical algorithm."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
PIN='4656133dbb2d0b6118197ea396ea65673c8dd53a0e8022ba48bf3552a10b47ce'
BYOL_PIN='9c876b70f6e07f9006bdf7f1c2ea197528b1d45645e65c38e3af7d02ffa7d9ae'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(bank):
    dest=ROOT/bank;dest.mkdir(exist_ok=True)
    local=bank in ['fresh_simclr','recovered_byol'];k=50 if bank=='imagenet50' else 100
    if local:
        bankroot=Path('/private/tmp/local-bank-recovery-20261212/byol') if bank=='recovered_byol' else Path('/private/tmp/gv-full-simclr-20261211')
        source=P/'adaptive_coverage/partition/partition.py'
        rawfile=bankroot/'eligible.npy';idsfile=bankroot/'eligible_rows.npy'
        meta=json.loads((P/'graph_variance_weight_20261211/portable_full/manifest.json').read_text())
        if bank=='recovered_byol':
            cert=json.loads((P/'local_bank_recovery_20261212/byol_manifest.json').read_text())
            assert sha(rawfile)==cert['splits']['eligible']['sha256'] and sha(idsfile)==cert['eligible_rows_sha256']
        else:assert sha(rawfile)==meta['files']['eligible'] and sha(idsfile)==meta['files']['eligible_rows']
        eligible=np.load(idsfile);raw=np.load(rawfile)
    else:
        source=P/'cifar100_partition_weights_20261203/partition.py'
        sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
        from maxhead import t
        t.CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
        _,src,view,eligible,_,_,_=t.archive(bank)
        rawfile=view/'train_features.npy';idsfile=src/'inputs/eligible.npy';raw=np.load(rawfile)
    assert sha(source)==PIN and len(np.unique(eligible))==len(eligible)==len(raw)
    unit=raw/np.linalg.norm(raw,axis=1,keepdims=True)
    if bank=='byol':
        archive=P/'cifar100_partition_weights_20261203/clusters.npz'
        assert sha(archive)==BYOL_PIN
        with np.load(archive) as f:
            np.testing.assert_array_equal(eligible,f['eligible'])
            groups=f['assignments'];centers=f['centers'];iterations=int(f['iterations'])
    else:
        spec=importlib.util.spec_from_file_location('pinned_spherical',source)
        code=importlib.util.module_from_spec(spec);spec.loader.exec_module(code)
        groups,centers,iterations=code.spherical_kmeans(unit,groups=k,seed=0,max_iterations=300)
    assert len(np.unique(groups))==k and len(groups)==len(raw)
    # Count near-tie boundaries explicitly across numeric backends.
    winners=(unit@centers.T).argmax(1)
    near=np.flatnonzero(groups!=winners)
    if len(near):
        values=unit[near]@centers.T
        assert np.max(values.max(1)-values[np.arange(len(near)),groups[near]])<5e-6
    path=dest/'partition.npz';tmp=dest/'partition.tmp.npz'
    np.savez_compressed(tmp,groups=groups.astype('int16'),centers=centers,eligible=eligible);tmp.replace(path)
    proof=dict(bank=bank,classes=k,count=len(groups),seed=0,iterations=iterations,source_sha256=PIN,
               input_sha256=sha(rawfile),eligible_sha256=sha(idsfile),group_sizes=np.bincount(groups,minlength=k).tolist(),
               file_sha256=sha(path),cluster_ids_sha256=hashlib.sha256(groups.astype('<i2').tobytes()).hexdigest(),
               original_byol_partition=BYOL_PIN if bank=='byol' else None,near_boundary_differences=len(near))
    (dest/'partition.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(bank,iterations,len(np.unique(groups)),proof['cluster_ids_sha256'],flush=True)


if __name__=='__main__':run(sys.argv[1])
