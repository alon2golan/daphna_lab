"""An inductive wrapper around the authors' pinned Poisson solver."""
import ast
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
import torch
import torch.nn.functional as F


PIN = '0a97fcc2b4ff2731e0086da2e5b48a1cae2109f5b17314eb5de86fe563400b54'


def authors():
    local = Path(__file__).resolve().parent / 'authors' / 'graphlearning.py'
    path = Path(os.environ.get('POISSON_AUTHORS', local if local.exists() else '/private/tmp/poisson-2020-graphlearning.py'))
    text = path.read_bytes()
    assert hashlib.sha256(text).hexdigest() == PIN
    code = text.decode()
    ns = {'np': np, 'sparse': sparse}
    names = {'exp_weight','weight_matrix','degrees','diag_multiply','degree_matrix','graph_laplacian','LabelsToVec','poisson'}
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.get_source_segment(code, node), str(path), 'exec'), ns)
    assert names <= ns.keys()
    return ns


def neighbors(train, test, device):
    z = F.normalize(torch.tensor(np.asarray(train), dtype=torch.float32, device=device), dim=1)
    def search(arr, same):
        ids, distances = [], []
        for pos in range(0,len(arr),192):
            query = z[pos:pos+192] if same else F.normalize(torch.tensor(np.asarray(arr[pos:pos+192]),dtype=torch.float32,device=device),dim=1)
            similarity = query @ z.T
            if same:
                ii = torch.arange(len(query),device=device)
                similarity[ii,pos+ii] = -torch.inf
            _, choice = similarity.topk(9,dim=1,sorted=True)
            # Twice-recomputed Euclidean distances (float64), never from rounded cosine scores.
            dif = query[:,None,:].double() - z[choice].double()
            dist = torch.linalg.vector_norm(dif,dim=2)
            d,k=dist.sort(dim=1);choice=choice.gather(1,k)
            distances.append(d.cpu().numpy());ids.append(choice.cpu().numpy())
        return np.concatenate(ids), np.concatenate(distances)
    return search(train,True), search(test,False), z


def geometry(train, test, device):
    released = authors()
    (idx,d),(test_ids,test_d),z = neighbors(train,test,device)
    n = len(train)
    ii = np.repeat(np.arange(n)[:,None],10,axis=1)
    jj = np.c_[np.arange(n),idx]; dd = np.c_[np.zeros(n),d]
    w = released['diag_multiply'](released['weight_matrix'](ii,jj,dd,10),0).tocsr()
    w.eliminate_zeros()
    assert not np.any(w.diagonal()) and np.asarray(w.sum(1)).min()>0
    weights=np.exp(-4*test_d**2/test_d[:,-1,None]**2);weights/=weights.sum(axis=1,keepdims=True)
    rr = np.repeat(np.arange(len(test)),9)
    ext=sparse.csr_matrix((weights.ravel(),(rr,test_ids.ravel())),shape=(len(test),n))
    return w,ext,z


def operators(w):
    d = np.asarray(w.sum(axis=1)).ravel()
    q = 1/(d+1e-10)
    dinv = sparse.diags(q,format='csr')
    laplace = sparse.diags(d,format='csr')-w
    transition=(sparse.eye(len(d),format='csr')-dinv@laplace).tocsr()
    walk=(w@dinv).tocsr()
    return d, q, transition, walk


def mixing_times(walk,degree,components,order,budgets,labels,device):
    n=len(degree); stationary=degree/degree.sum(); cases=[]; vectors=[]; rejected=[]
    for b in budgets:
        ids=order[:b]
        for case,(_,_,y) in labels.items():
            _,inv,counts=np.unique(y[ids],return_inverse=True,return_counts=True)
            v=1-counts[inv]/b;v=v/v.sum()
            occupied=np.unique(components[ids[v>0]])
            absent=~np.isin(components,occupied)
            if np.any(absent & (stationary>1/n)):
                rejected.append(dict(budget=b,condition=case,reason='unseeded component has vertex with stationary mass above tolerance',largest_unreachable=float(stationary[absent].max()),tolerance=1/n));continue
            masses=np.bincount(components[ids],weights=v,minlength=int(components.max()+1));target=np.bincount(components,weights=stationary);size=np.bincount(components)
            # W(D+1e-10 I)^-1 loses at most this fraction of total probability in 20,000 iterations.
            leak=1-(degree.min()/(degree.min()+1e-10))**20000
            if np.any((np.abs(masses-target)-leak)/size>1/n):
                rejected.append(dict(budget=b,condition=case,reason='component total cannot reach tolerance within 20000 steps',largest_unreachable=float(np.max(np.abs(masses-target)/size)),tolerance=1/n));continue
            column=np.zeros(n);column[ids]=v;vectors.append(column);cases.append((b,case))
    if not cases:return {},rejected
    p=np.stack(vectors,axis=1);stopping={};active=np.arange(len(cases))
    if device=='cuda':
        mat=torch.sparse_csr_tensor(torch.from_numpy(walk.indptr.astype('int32')),torch.from_numpy(walk.indices.astype('int32')),torch.from_numpy(walk.data),size=walk.shape).to(device)
        p=torch.from_numpy(p).to(device);stationary=torch.from_numpy(stationary[:,None]).to(device)
    else:mat=walk;stationary=stationary[:,None]
    for t in range(1,20001):
        p=mat@p
        if t<50:continue
        diff=(p-stationary).abs().amax(0).cpu().numpy() if device=='cuda' else np.max(np.abs(p-stationary),axis=0)
        mixed=diff<=1/n
        for k in active[mixed]:stopping[cases[k]]=t
        if mixed.any():
            active=active[~mixed]
            if not len(active):break
            p=p[:,~mixed].contiguous() if device=='cuda' else np.ascontiguousarray(p[:,~mixed])
    for k in active if len(stopping)<len(cases) else []:
        b,case=cases[k];rejected.append(dict(budget=b,condition=case,reason='historical mixing still above tolerance at 20000 steps',largest_unreachable=None,tolerance=1/n))
    return stopping,rejected


def cell_masses(z,order,budgets):
    saved={};best=torch.full((len(z),),-torch.inf,device=z.device);owner=torch.zeros(len(z),dtype=torch.int64,device=z.device)
    for start in range(0,len(order),100):
        last=start+100
        sim=z[torch.as_tensor(order[start:last],device=z.device)]@z.T
        val,pos=sim.max(0);take=val>best
        owner[take]=start+pos[take];best=torch.maximum(best,val)
        if last in budgets:
            counts=torch.bincount(owner,minlength=last).cpu().numpy()
            assert counts.sum()==len(z)
            saved[last]=last*counts/len(z)
    return saved


def source(labels, weights):
    classes, inv, counts=np.unique(labels,return_inverse=True,return_counts=True)
    y=np.eye(len(classes))[inv]
    mu=(weights[:,None]*y).sum(0)/weights.sum()
    rhs=weights[:,None]*(y-mu)
    np.testing.assert_allclose(rhs.sum(axis=0),0,atol=1e-10)
    return classes, rhs, len(labels)/counts
