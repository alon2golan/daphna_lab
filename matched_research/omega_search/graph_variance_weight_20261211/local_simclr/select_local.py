"""Exact graph V-opt targets and cold-start unit-weight controls on a portable feature bank."""
import ast
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import selector as gv


def release_query():
    source=Path("/tmp/gv-local-simclr-20261211/prob_cover.py")
    assert hashlib.sha256(source.read_bytes()).hexdigest()=="7be124e6335b3a3be5ac59a5fe5086c32f9a5437cf2f1772815439f29ceb6e92"
    cls=next(node for node in ast.parse(source.read_text()).body if isinstance(node,ast.ClassDef) and node.name=="ProbCover")
    node=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=="select_samples")
    plain=ast.get_source_segment(source.read_text(),node)
    old="np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    assert plain.count(old)==1
    code=[plain,plain.replace(old,"np.bincount(cur_df.x, weights=self.omega[cur_df.y.to_numpy()], minlength=len(self.relevant_indices))")]
    functions=[]
    for fn in code:
        ns={"np":np};exec(compile(fn,str(source),"exec"),ns);functions.append(ns["select_samples"])
    return functions


def ball(graph,phi,dynamic,budget):
    funcs=release_query()
    n=len(phi);row,col=graph.nonzero()
    picked=np.empty(0,int)
    for b in range(0,budget,100):
        remaining=np.setdiff1d(np.arange(n),picked);ordered=np.r_[picked,remaining];inv=np.argsort(ordered)
        x,y=inv[row],inv[col];idx=np.lexsort((y,x))
        w=gv.weights(phi,gv.transformed(phi,picked)) if dynamic else np.ones(n)
        obj=SimpleNamespace(lSet=picked,uSet=remaining,budgetSize=100,relevant_indices=ordered,
                            graph_df=pd.DataFrame(dict(x=x[idx],y=y[idx])),omega=w[ordered])
        with open(os.devnull,"w") as null,redirect_stdout(null):
            q,_=funcs[int(dynamic)](obj)
        if len(np.unique(q))!=100 or np.intersect1d(q,picked).size:
            # Stock hard coverage has no legal positive-gain next pick after exhaustion.
            break
        picked=np.r_[picked,q]
    return picked


def select(kernel,classes,output,budget=1400):
    output=Path(output);output.mkdir(exist_ok=True,parents=True)
    gv.self_check()
    schur=gv.normalized_graph(kernel)
    phi,meta=gv.coordinates(schur,classes)
    raw=np.zeros(len(phi));base=[];edge=kernel
    for j in range(0,budget,100):
        base.extend(gv.gaussian_batch(edge,raw,base,np.ones(len(phi)),100))
        if j==0:edge=gv.positive_edges(kernel,raw)
    methods={"maxherding":np.array(base),"gv_maxherding":gv.gaussian_order(kernel,phi,budget,base[:100]),
             "direct_vopt":gv.direct_order(phi,budget)}
    graph=sparse.csr_matrix(kernel>np.float32(np.exp(-.65**2)))
    for name,dyn in [("probcover",False),("gv_probcover",True)]:methods[name]=ball(graph,phi,dyn,budget)
    for name,order in methods.items():
        assert len(np.unique(order))==len(order) and len(order)>0
        np.save(output/(name+".npy"),order)
    (output/"geometry.json").write_text(json.dumps(dict(eigen=meta,eligible=len(phi),classes=classes,edges=graph.nnz,
        budgets={k:len(v) for k,v in methods.items()},orders={k:hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for k,v in methods.items()}),indent=2))
    return methods


if __name__=="__main__":
    from extract import DATA
    x=np.load(DATA/"eligible.npy");x/=np.linalg.norm(x,axis=1,keepdims=True)
    kernel=np.exp(-np.maximum(2-2*x@x.T,0)).astype(np.float32)
    np.save(DATA/"kernel.npy",kernel)
    select(kernel,100,DATA/"orders")
