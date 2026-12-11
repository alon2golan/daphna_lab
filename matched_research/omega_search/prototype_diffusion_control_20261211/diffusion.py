"""Frozen CVPR 2019 graph inference and inductive, test-to-training prediction."""
import inspect
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
import torch

ROOT = Path(__file__).resolve().parent
P = Path("/cs/labs/daphna/tomn/projects")
MAX = P/"prototype_maxherding_20261211"
sys.path.insert(0,str(MAX))
from maxhead import membership, native_archive, t, write_csv


def neighbors(z, queries, training):
    values, indices = [], []
    for start in range(0, len(queries), 256):
        sims = queries[start:start+256] @ z.T
        if training:
            rows = torch.arange(len(sims),device=z.device)
            sims[rows,start+rows] = -torch.inf
        scores, ids = torch.topk(sims,50,dim=1,sorted=True)
        assert scores.min().item() > 0
        values.append(scores.cpu().numpy() ** 3)
        indices.append(ids.cpu().numpy())
    return np.concatenate(values), np.concatenate(indices)


def graph(values, ids):
    n = len(ids)
    w = sp.csr_matrix((values.ravel(),(np.repeat(np.arange(n),50),ids.ravel())),shape=(n,n))
    w = w + w.T
    assert w.diagonal().max() == 0
    d = sp.diags(1 / np.sqrt(np.asarray(w.sum(axis=1)).ravel()))
    normalized = (d @ w @ d).tocsr()
    return (sp.eye(n,format="csr",dtype=np.float32) - .99*normalized).tocsr()


def solve(matrix, rhs):
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared = residual.square().sum(0)
    tolerance = squared * 1.e-12
    for _ in range(20):
        product = matrix @ direction
        step = torch.where(squared > tolerance,squared/(direction*product).sum(0).clamp_min(1e-30),0.)
        x += step * direction
        residual -= step * product
        new_squared = residual.square().sum(0)
        beta = torch.where(new_squared > tolerance,new_squared/squared.clamp_min(1e-30),0.)
        direction = residual + beta * direction
        squared = new_squared
    return x


def inputs(bank):
    full = tuple(range(100,1401,100))
    if bank == "stl10":
        base = P/"prototype_stl10_20261211"
        info = t.read(base/"inputs/manifest.json")["files"]
        def load(name):
            f = base/"inputs"/(name+".npy")
            assert t.sha(f)==info[name]
            return np.load(f)
        order = np.load(base/"authors_maxherding.npy")
        cases = [(int(c.split("draw")[-1]), c.split("_")[0], load(c), info[c], full) for c in info if c.startswith("sym")]
        cases.append((-1,"clean",load("train_targets"),info["train_targets"],(100,400,800,1400)))
        return load("train_features"),load("test_features"),load("test_targets"),np.arange(5000),order,cases
    x,test,samples,eligible,order,observed,hashes = native_archive(bank)
    cases = [(0,c,y,hashes[c],full) for c,y in observed.items()]
    for draw in (2026121201,2026121202):
        meta = t.read(MAX/"confirmation"/str(draw)/bank/"manifest.json")
        for c,path in meta["noise_paths"].items():
            h=meta["annotations"][c]
            assert t.sha(Path(path))==h
            cases.append((draw,c,np.load(path)[eligible],h,(200,400,800,1400)))
    return x,test,samples["official_test"][1],eligible,order,cases


def score(bank):
    x,test,truth,eligible,order,cases = inputs(bank)
    assert len(np.unique(order))==len(order)==1400
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    as_unit = lambda a: torch.nn.functional.normalize(torch.tensor(np.asarray(a),dtype=torch.float32,device=dev),dim=1)
    z=as_unit(x)
    mat=graph(*neighbors(z,z,True))
    nv,ni=neighbors(z,as_unit(test),False)
    nw=torch.from_numpy(nv/nv.sum(1,keepdims=True)).to(dev)
    idx=torch.from_numpy(ni).to(dev)
    sparse=torch.sparse_csr_tensor(torch.tensor(mat.indptr,dtype=torch.int32),torch.tensor(mat.indices,dtype=torch.int32),
                                   torch.from_numpy(mat.data),size=mat.shape).to(dev)
    out=ROOT/bank
    out.mkdir(exist_ok=True)
    records=[]
    for draw,case,y,h,budgets in cases:
        for b in budgets:
            ids=order[:b]; yy=y[ids]; cls,inv,counts=np.unique(yy,return_inverse=True,return_counts=True)
            rhs=torch.zeros((len(z),len(cls)),device=dev)
            rhs[torch.from_numpy(ids).to(dev),torch.from_numpy(inv).to(dev)]=torch.tensor(1./counts[inv],device=dev,dtype=torch.float32)
            sol=solve(sparse,rhs)
            if not records:
                precision = {"rtol" if "rtol" in inspect.signature(cg).parameters else "tol": 1e-6}
                reference=cg(mat.astype(np.float64),rhs[:,0].cpu().numpy().astype(np.float64),maxiter=20,**precision)[0]
                np.testing.assert_allclose(sol[:,0].cpu().numpy(),reference,rtol=3e-4,atol=3e-6)
            probs=torch.nn.functional.normalize(sol.clamp_min(0),p=1,dim=1)
            pred=torch.cat([(probs[i]*w[:,:,None]).sum(1).argmax(1) for i,w in zip(idx.split(256),nw.split(256))])
            records.append(dict(bank=bank,draw=draw,condition=case,budget=b,seed=0,annotation_sha256=h,
                                membership_key=membership(eligible[ids],yy),test_count=len(truth),accuracy=100*np.mean(cls[pred.cpu().numpy()]==truth)))
        write_csv(out/"accuracy.csv",records)
        print(bank,draw,case,len(records),flush=True)


if __name__ == "__main__":
    score(sys.argv[1])
