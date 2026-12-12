import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scatter import CASES

ROOT=Path(__file__).resolve().parent
P=ROOT.parent


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def membership(a,b):
    h=hashlib.sha256()
    for arr in (a,b):
        v=np.ascontiguousarray(arr,dtype=np.int64);h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()


def bank_inputs(bank):
    if bank=='fresh_simclr':
        sys.path.insert(0,str(P/'prototype_asymmetric_20261211/fresh_simclr'))
        import measure
        x,z,y,eligible,order,obs=measure.inputs()
        measure.transfer.ROOT=measure.CACHE
        stock=measure.transfer.original(False)
        return x,z,y,eligible,order,obs,stock,measure.transfer
    sys.path.insert(0,str(P/'prototype_maxherding_20261211'))
    from maxhead import native_archive,t
    t.CASES=CASES
    x,z,sets,eligible,order,obs,pins=native_archive(bank)
    return x,z,sets['official_test'][1],eligible,order,{c:(0,pins[c],ys) for c,ys in obs.items()},t.original(False),t


def cache(bank):
    if bank=='fresh_simclr':return Path('/private/tmp/within-scatter-prototypes-20261212')
    return ROOT/bank/'cache'


def get_neighbors(bank,x,archive):
    if bank in ['byol','simclr']:
        folder=P/'prototype_transfer_20261211/confirmation'/bank/'geometry'
        source=folder/'neighbors.npy';near=np.load(source)
        cert=json.loads((folder/'manifest.json').read_text())
        expected=cert['neighbor_hash']
    else:
        if bank=='fresh_simclr':
            kernel_path=Path('/private/tmp/gv-full-simclr-20261211/kernel.npy')
            expected=json.loads((P/'prototype_asymmetric_20261211/fresh_simclr/geometry.json').read_text())['neighbor_sha256']
        else:
            kernel_path=Path(json.loads((P/'directional_label_weight_20261212'/bank/'geometry.json').read_text())['kernel'])
            expected=json.loads((P/'prototype_transfer_20261211'/bank/'audit.json').read_text())['raw_neighbor_order_sha256']
        if kernel_path.is_file():
            kk=np.load(kernel_path,mmap_mode='r')
            z=x.astype(np.float64);z/=np.linalg.norm(z,axis=1,keepdims=True)
            near=np.empty((len(x),13),dtype='int32')
            for lo in range(0,len(x),64):
                slab=kk[lo:lo+64].copy();slab[np.arange(len(slab)),lo+np.arange(len(slab))]=-np.inf
                floor=np.partition(slab,len(x)-13,axis=1)[:,len(x)-13]
                for i,scores in enumerate(slab):
                    pool=np.flatnonzero(scores>=floor[i]-5e-6)
                    cos=z[pool]@z[lo+i]
                    near[lo+i]=pool[np.lexsort((pool,-cos))[:13]]
        else:near=archive.neighbors(x)
        if digest(near.astype('<i4'))!=expected:near=archive.neighbors(x)
    assert digest(near.astype('<i4'))==expected and len(near)==len(x)
    return near,expected


def prepare(bank):
    x,test,truth,eligible,order,obs,stock,archive=bank_inputs(bank)
    dest=ROOT/bank;dest.mkdir(exist_ok=True)
    folder=cache(bank);folder.mkdir(parents=True,exist_ok=True)
    near,pin=get_neighbors(bank,x,archive)
    z=stock['unit'](x);v=stock['unit'](test)
    res=stock['local_residuals'](z,near).astype(np.float64);res-=res.mean(0)
    local_cov=res.T@res/len(res);del res
    mu=z.mean(0,dtype=np.float64)
    delta=z.astype(np.float64)-mu
    global_cov=delta.T@delta/len(z);del delta
    f=folder/'cov.npz';tmp=folder/'cov.tmp.npz'
    np.savez(tmp,local_cov=local_cov,global_cov=global_cov,mu=mu);tmp.replace(f)
    np.save(folder/'z_order.npy',z[order]);np.save(folder/'test_unit.npy',v)
    audit=dict(bank=bank,count=len(x),dimension=x.shape[1],test=len(truth),eligibility_hash=digest(eligible.astype('<i8')),
        global_order_hash=digest(eligible[order].astype('<i8')),train_hash=digest(x),test_hash=digest(test),test_labels=digest(truth),
        source_neighbors=pin,local_matrix=digest(local_cov),global_matrix=digest(global_cov),fixed_sources=archive.PINS,
        annotation_hashes={c:q[1] for c,q in obs.items()})
    (dest/'geometry.json').write_text(json.dumps(audit,indent=2)+'\n')
    np.save(dest/'test_truth.npy',truth)
    print('prepared',bank,x.shape, pin,flush=True)


if __name__=='__main__':prepare(sys.argv[1])
