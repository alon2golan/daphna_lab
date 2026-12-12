"""Exact lazy greedy with within-batch occupancy updates."""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

from hierarchy import Occupancy
HERE=Path(__file__).resolve().parent
BUDGETS=tuple(range(100,1401,100))


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<i8').tobytes()).hexdigest()


def trajectory(ker, packed, classes, mode, kind, max_budget=1400, batch_size=100, brute=False):
    from selector import positive_edges
    n=ker.shape[0]
    state=Occupancy(packed,classes)
    covered=np.zeros(n)
    used=np.zeros(n,bool)
    history=[];checks=[]
    for b in range(batch_size,max_budget+1,batch_size):
        w=state.weights(b,mode)
        sparse_input=sparse.isspmatrix_csr(ker)
        def gain(i,wt):
            if sparse_input:
                s=slice(ker.indptr[i],ker.indptr[i+1])
                targets=ker.indices[s]
                improvement=np.maximum(np.asarray(ker.data[s],dtype=np.float64)-covered[targets],0.)
                return np.dot(improvement,wt[targets])
            return np.dot(np.maximum(ker[i].astype(np.float64)-covered,0.),wt)
        available=np.flatnonzero(~used)
        if not history:
            if sparse_input:
                base=np.asarray(ker.sum(axis=1),dtype=np.float64).ravel()
            else:
                base=np.empty(n)
                for j in range(0,n,48):
                    slab=ker[j:j+48]
                    base[j:j+len(slab)]=np.sum(slab,axis=1,dtype=np.float64)
            scores=base[available]*w[0]
            assert np.all(w==w[0])
        else:
            scores=np.array([gain(i,w) for i in available])
        if mode!="unit":
            mult=state.weights(b,"multi");single=state.weights(b,"single")
            alt=single if mode=="multi" else mult
            other=scores if np.array_equal(w,alt) else np.array([gain(i,alt) for i in available])
            r1=rankdata(scores);r2=rankdata(other)
            checks.append(dict(start=len(history),endpoint=b,target_mean_abs=float(np.abs(mult-single).mean()),
                target_fraction_different=float(np.mean(abs(mult-single)>1e-11)),
                score_rank_correlation=float(np.corrcoef(r1,r2)[0,1]) if np.ptp(r1) and np.ptp(r2) else 1.,
                same_best_on_same_history=bool(available[np.argmax(scores)]==available[np.argmax(other)])))
        heap=[(-float(s),int(i),0) for i,s in zip(available,scores)]
        heapq.heapify(heap)
        for step in range(batch_size):
            while True:
                neg,i,stamp=heapq.heappop(heap)
                if step==stamp: break
                heapq.heappush(heap,(-gain(i,w),i,step))
            if brute:
                remaining=np.flatnonzero(~used)
                exact=np.array([gain(ix,w) for ix in remaining])
                assert i==remaining[np.argmax(exact)],(step,i,remaining[np.argmax(exact)])
            if -neg<=0: raise ValueError(f"Positive coverage exhausted after {len(history)}")
            used[i]=True;history.append(i)
            if sparse_input:
                s=slice(ker.indptr[i],ker.indptr[i+1]);idx=ker.indices[s]
                covered[idx]=np.maximum(covered[idx],ker.data[s])
            else:
                np.maximum(covered,ker[i],out=covered)
            state.add(i)
            w=state.weights(b,mode)
        if kind=="maxherding" and not sparse_input and b<max_budget:
            ker=positive_edges(ker,covered)
        print(kind,mode,b,flush=True)
    return np.asarray(history),checks


def main(bank,kind):
    previous=HERE.parent/"graph_variance_weight_20261211"
    sys.path.insert(0,str(previous))
    import order
    kernel,balls,ids,max_ref,pc_ref,source=order.raw_inputs(bank)
    root=HERE/bank
    with np.load(root/'tree.npz') as n: packed=dict(n)
    tree_info=json.loads((root/'tree.json').read_text())
    assert source['feature_sha256']==tree_info['features'] and source['eligible_sha256']==tree_info['eligible_sha256']
    assert order.sha(root/'tree.npz')==tree_info['tree_sha256']
    refs=np.asarray(max_ref if kind=="maxherding" else pc_ref)[:1400]
    k=kernel if kind=="maxherding" else balls.tocsr()
    rootorders=root/'orders';rootorders.mkdir(exist_ok=True)
    def save(name,h):
        dest=rootorders/(name+'.npz')
        temp=rootorders/(name+'.tmp.npz')
        np.savez_compressed(temp,local=h,rows=ids[h])
        temp.replace(dest)
        return dict(sha256=order.sha(dest),local_order_sha256=digest(h),rows_sha256=digest(ids[h]))
    replay,_=trajectory(k,packed,source['classes'],'unit',kind)
    np.testing.assert_array_equal(replay,refs)
    audit=dict(source=source,unit_replay=1400,parent=save(kind,replay),arms={})
    results={}
    for mode in ('multi','single'):
        h,diagnostic=trajectory(k,packed,source['classes'],mode,kind)
        assert h[0]==refs[0] and len(h)==len(np.unique(h))==1400
        arm=mode+'_'+kind
        audit['arms'][arm]=dict(**save(arm,h),first_image=int(h[0]),same_history=diagnostic,
            overlap_parent={b:len(np.intersect1d(h[:b],refs[:b])) for b in BUDGETS})
        results[mode]=h
        (root/(kind+'_audit.pending')).write_text(json.dumps(audit,indent=2)+'\n')
        (root/(kind+'_audit.pending')).replace(root/(kind+'_audit.json'))
    if source['classes']==100: np.testing.assert_array_equal(results['multi'][:100], results['single'][:100])
    audit['overlap_multi_single']={b:int(len(np.intersect1d(results['multi'][:b],results['single'][:b]))) for b in BUDGETS}
    (root/(kind+'_audit.pending')).write_text(json.dumps(audit,indent=2)+'\n')
    (root/(kind+'_audit.pending')).replace(root/(kind+'_audit.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('parent',choices=['probcover','maxherding'])
    a=p.parse_args();main(a.bank,a.parent)
