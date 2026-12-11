"""One ablation of the existing portable geometry. Reuse each bank's original selector."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

import numpy as np
from scipy import sparse

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import selector
METHODS={"spherical_max":"maxherding","spherical_pc":"probcover"}


def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def directions(phi):
    norm=np.linalg.norm(phi,axis=1)
    assert norm.min()>0
    rows=phi/norm[:,None]
    np.testing.assert_allclose(np.einsum("ij,ij->i", rows,rows),np.ones(len(rows)),rtol=0,atol=1e-12)
    np.testing.assert_allclose(selector.weights(rows,rows),0.5,rtol=0,atol=1e-12)
    return rows


def inverse_rows(phi,history):
    return phi if len(history)==0 else selector.transformed(phi,history)


def design_weight(phi,posterior):
    return np.full(len(phi),0.5) if posterior is phi else selector.weights(phi,posterior)


def variant(function, expected, replacement, changes):
    source=inspect.getsource(function)
    assert source.count(expected)==1
    scope={**function.__globals__,**changes}
    exec(compile(source.replace(expected,replacement),inspect.getfile(function),"exec"),scope)
    return scope[function.__name__]


def order_cifar(folder):
    sys.path.insert(0,str(HERE.parent/"local_simclr"))
    import select_local
    data=Path("/private/tmp/gv-local-simclr-20261211")
    kernel=np.load(data/"kernel.npy",mmap_mode="r")
    raw,eigen=selector.coordinates(selector.normalized_graph(kernel),100)
    phi=directions(raw)
    out=folder/"orders";out.mkdir(exist_ok=True,parents=True)
    gaussian=selector.greedy_trajectory(kernel,lambda s:design_weight(phi,inverse_rows(phi,s)),1400)
    graph=sparse.csr_matrix(kernel>np.float32(np.exp(-.65**2)))
    scope={**select_local.ball.__globals__,"gv":SimpleNamespace(weights=design_weight,transformed=inverse_rows)}
    select_ball=FunctionType(select_local.ball.__code__,scope)
    pc=select_ball(graph,phi,True,1400)
    np.save(out/"spherical_max.npy",gaussian);np.save(out/"spherical_pc.npy",pc)
    return data/"orders",dict(eigen=eigen,minimum_row_norm=float(np.linalg.norm(raw,axis=1).min()),kernel_sha256=digest(data/"kernel.npy"))


def order_stl(folder):
    sys.path.insert(0,str(HERE.parent/"portable_stl"))
    import run as stl
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    def coordinates(graph,classes):
        raw,meta=selector.coordinates(graph,classes)
        return directions(raw),meta
    acquire=variant(stl.acquire,'("spectral_direct", "probcover", "spectral_pc", "maxherding", "spectral_max")',
                    '("spectral_pc", "spectral_max")',dict(CACHE=folder,ROOT=folder,coordinates=coordinates,
                    transformed=inverse_rows,weights=design_weight))
    acquire()
    for name,src in (("spherical_max","spectral_max"),("spherical_pc","spectral_pc")):
        (folder/"orders"/(src+".npy")).replace(folder/"orders"/(name+".npy"))
    return stl.CACHE/"orders",json.loads((folder/"orders.json").read_text())


def main(bank):
    folder=HERE/bank;folder.mkdir(exist_ok=True)
    parent,proof=(order_cifar if bank=="local_simclr" else order_stl)(folder)
    checks={}
    for method,base in METHODS.items():
        p=folder/"orders"/(method+".npy");q=parent/(base+".npy")
        a,b=np.load(p),np.load(q)
        assert len(a)==len(np.unique(a)) and 100<=len(a)<=1400
        np.testing.assert_array_equal(a[:100],b[:100])
        checks[method]=dict(order_sha256=digest(p),parent_order_sha256=digest(q),count=len(a),first100_replay=100)
    (folder/"audit.json").write_text(json.dumps(dict(bank=bank,design=proof,orders=checks),indent=2)+"\n")
    print(bank,checks,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank",choices=("local_simclr","portable_stl"));main(p.parse_args().bank)
