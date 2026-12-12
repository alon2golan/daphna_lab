"""Store positive edges once. Recompute competing row sums with the released float32 objective."""
import heapq
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

from geometry import CACHE, count, sha


def rbf(dist,h):
    return torch.exp(-1.0*(torch.from_numpy(np.ascontiguousarray(dist))/h)**2).numpy()


def select_dense(kernel,labeled,weights,size=100):
    n=len(weights);w=torch.from_numpy(weights)
    coverage=(kernel[:labeled].max(axis=0) if labeled else np.zeros(n,np.float32))
    costs=np.empty(n,np.float32)
    for start in range(0,n,16):
        k=torch.from_numpy(np.array(kernel[start:start+16]));d=(k-torch.from_numpy(coverage)).clamp_min_(0)
        costs[start:start+len(k)]=(d*w).mean(1).numpy()
    heap=[(-float(costs[i]),i,0) for i in range(labeled,n)];heapq.heapify(heap);order=[]
    for step in range(size):
        while True:
            value,i,last=heapq.heappop(heap)
            delta=np.maximum(kernel[i]-coverage,0.)
            if last==step:break
            exact=(torch.from_numpy(delta)*w).mean().item()
            heapq.heappush(heap,(-exact,i,step))
        order.append(i);coverage+=delta
    return np.asarray(order,dtype=np.int64)


def initial_kernel(dist,can):
    f=CACHE/'cold_kernel.npy'
    if f.is_file():return np.load(f,mmap_mode='r')
    tmp=CACHE/'cold_kernel.pending.npy';k=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(can),len(can)))
    for lo in range(0,len(can),32):
        ids=can[lo:lo+32];k[lo:lo+len(ids)]=rbf(dist[np.ix_(ids,can)],1.)
    k.flush();del k;tmp.replace(f);return np.load(f,mmap_mode='r')


def positive(dist,first):
    n=len(dist);radii=dist[first].min(axis=0);pointers=[0];indices=[];values=[]
    for lo in range(0,n,64):
        v=np.asarray(dist[lo:lo+64]);row,col=np.nonzero(v<radii)
        counts=np.bincount(row,minlength=len(v));pointers.extend((pointers[-1]+np.cumsum(counts)).tolist());indices.append(col.astype(np.int32));values.append(v[row,col]);
    return sparse.csr_matrix((np.concatenate(values),np.concatenate(indices),np.asarray(pointers)),shape=(n,n))


def select_sparse(edge,dist,hist,can,h,weights,size=100):
    relevant=np.r_[hist,can];n=len(relevant);m=len(hist)
    graph=edge[can][:,relevant].tocsr();graph.sort_indices()
    cover=rbf(dist[np.ix_(hist,relevant)].min(axis=0),h)
    kernel=rbf(graph.data,h)
    w=weights[relevant].astype(np.float32);w[:m]=0
    v=np.maximum(kernel-cover[graph.indices],0)*w[graph.indices]
    # Nonnegative raw sums give rigorous conservative floating-point upper bounds even
    # if torch reduced every one of the n float32 terms sequentially.
    dv=sparse.csr_matrix((v.astype(np.float64),graph.indices,graph.indptr),shape=graph.shape)
    full=np.asarray(dv.sum(axis=1)).ravel()/n
    eps=np.finfo(np.float32).eps/2; upper=full/(1-(n+2)*eps)
    heap=[(-u,idx,-1) for idx,u in enumerate(upper)];heapq.heapify(heap)
    scratch=np.zeros(n,np.float32);buf=torch.from_numpy(scratch)
    order=[];computations=0
    for step in range(size):
        while True:
            _,i,last=heapq.heappop(heap)
            sl=slice(graph.indptr[i],graph.indptr[i+1]);j=graph.indices[sl];gain=np.maximum(kernel[sl]-cover[j],0)
            if last==step:break
            scratch[j]=gain*w[j];score=buf.mean().item();scratch[j]=0
            computations+=1;heapq.heappush(heap,(-score,i,step))
        order.append(can[i]);cover[j]+=gain
    return np.asarray(order),computations


def main():
    import json,time
    torch.set_num_threads(2)
    d=np.load(CACHE/'distances.npy',mmap_mode='r');can=np.load(CACHE/'cold_candidates.npy');assert len(can)==count()(0,100,35000)
    k=initial_kernel(d,can);ts=time.monotonic()
    cold=can[select_dense(k,0,np.ones(len(can),np.float32))];np.save(CACHE/'cold.npy',cold)
    print('35,000 sampled rows, 100 cold selections, seconds',time.monotonic()-ts,flush=True)
    graph=positive(d,cold);sparse.save_npz(CACHE/'positive.npz',graph,compressed=False)
    from geometry import ROOT
    (ROOT/'cold.json').write_text(json.dumps(dict(selected_sha256=sha(cold),candidate_sha256=sha(can),positive_edges=graph.nnz,float32_gain=True,actual_candidates=len(can)),indent=2)+'\n')
    print('stored positive edges',graph.nnz,flush=True)

if __name__=='__main__':main()
