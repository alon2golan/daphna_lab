"""Exact full-pool local geometry, single dense float32 disk map, streamed graph construction."""
import ast
import hashlib
import heapq
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from prepare import DATA,ROOT,sha
from select_local import ball
sys.path.insert(0,str(ROOT.parent))
import selector as g

ORDERS=DATA/"orders"
ORDERS.mkdir(exist_ok=True)


def store(name,a):
    assert a.ndim==1 and len(np.unique(a))==len(a)==1400 and a.min()>=0 and a.max()<45000
    tmp=ORDERS/(name+".pending.npy");np.save(tmp,a.astype(np.int64));tmp.replace(ORDERS/(name+".npy"))
    print("Saved",name,flush=True)


def canonical_max(kernel):
    path=ROOT.parents[1]/"balanced_coverage_20261211/gaussian_order.py"
    text=path.read_text()
    fn=next(i for i in ast.parse(text).body if isinstance(i,ast.FunctionDef) and i.name=="choose")
    ns={"np":np,"heapq":heapq};exec(compile(ast.get_source_segment(text,fn),str(path),"exec"),ns)
    return ns["choose"](kernel,1400),sha(path)


def raw_geometry():
    z=np.load(DATA/"eligible.npy");z/=np.linalg.norm(z,axis=1,keepdims=True)
    assert z.shape==(45000,512)
    path=DATA/"kernel.npy"
    if not path.exists():
        tmp=DATA/"kernel.pending.npy"
        bank=np.lib.format.open_memmap(tmp,mode="w+",dtype="float32",shape=(len(z),len(z)))
        for i in range(0,len(z),64):
            slab=z[i:i+64]@z.T
            np.multiply(slab,2,out=slab);np.subtract(2,slab,out=slab);np.maximum(slab,0,out=slab)
            np.negative(slab,out=slab);np.exp(slab,out=slab);bank[i:i+len(slab)]=slab
            if i%4096==0:bank.flush();print("kernel",i,flush=True)
        bank.flush();del bank;tmp.replace(path)
    a=np.load(path,mmap_mode="r")
    for i in (0,12345,44999):
        np.testing.assert_allclose(a[i,:100],np.exp(-np.sum((z[i]-z[:100])**2,axis=1)),atol=2e-6)
    # Recheck only numerical boundary cases with a direct Euclidean calculation.
    graphs=[];cut=np.float32(np.exp(-.65**2)); near=0; changed=0
    for i in range(0,len(z),64):
        slab=a[i:i+64];edges=slab>cut
        ri,ci=np.nonzero(np.abs(slab-cut)<2e-6)
        if len(ri):
            exact=np.linalg.norm(z[i+ri]-z[ci],axis=1)<.65
            near+=len(ri);changed+=np.count_nonzero(exact!=edges[ri,ci]);edges[ri,ci]=exact
        graphs.append(sparse.csr_matrix(edges))
    balls=sparse.vstack(graphs,format="csr");assert balls.diagonal().all()
    return a,balls,int(near),int(changed)


def run():
    g.self_check()
    a,balls,near,changed=raw_geometry()
    print("exact RBF and hard-radius graph",balls.nnz,flush=True)
    raw,srchash=canonical_max(a)
    store("maxherding",raw)
    control=ball(balls,np.zeros((len(a),1)),False,1400);store("probcover",control)
    print("start normalized graph",flush=True)
    phi,eig=g.coordinates(g.normalized_graph(a),100)
    np.save(DATA/"phi.npy",phi)
    # Native ProbCover routines are byte-identical except adding weights to bincount.
    # A constant column produces the same positive weight at every target in each batch.
    # Use a constant dyadic weight (1) explicitly to avoid arbitrary float tie splitting.
    import select_local as local
    old=local.gv.weights
    try:
        local.gv.weights=lambda values,posterior:np.ones(len(values))
        unit=ball(balls,np.zeros((len(a),1)),True,1400)
    finally:local.gv.weights=old
    np.testing.assert_array_equal(control,unit)
    store("gv_probcover",ball(balls,phi,True,1400))
    store("direct_vopt",g.direct_order(phi,1400))
    store("gv_maxherding",g.gaussian_order(a,phi,1400,raw[:100]))
    covered=np.zeros(len(a));picked=[];edges=a
    for _ in range(14):
        picked.extend(g.gaussian_batch(edges,covered,picked,np.ones(len(a)),100))
        if len(picked)==100:
            edges=g.positive_edges(a,covered)
            sparse.save_npz(DATA/"unit_positive_edges.npz",edges,compressed=False)
    np.testing.assert_array_equal(picked,raw)
    stats=dict(eligible=len(a),eigen=eig,maxherding_replay=1400,probcover_replay=1400,unit_source_hash=srchash,
               radius_edges=int(balls.nnz),near_radius_rechecked=near,radius_decisions_corrected=changed,
               orders={f.stem:sha(f) for f in sorted(ORDERS.glob("*.npy")) if not f.stem.startswith("uherding")})
    (ROOT/"geometry.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":run()
