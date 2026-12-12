"""Exact global and independent one-vote uncertainty for a fixed cluster/class table."""
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment


def gaps(counts):
    counts=np.asarray(counts,dtype=np.int64)
    c=len(counts)
    assert counts.shape==(c,c) and counts.min()>=0
    rows,pi=linear_sum_assignment(counts,maximize=True)
    np.testing.assert_array_equal(rows,np.arange(c))
    d=counts[rows,pi,None]-counts[:,pi]
    distance=d.copy()
    for k in range(c):
        distance=np.minimum(distance,distance[:,k,None]+distance[k,None,:])
    assert (distance.diagonal()==0).all()
    regret=np.empty_like(d)
    regret[:,pi]=d+distance.T
    assert regret.min()==0 and (regret[rows,pi]==0).all()
    return regret,int(counts[rows,pi].sum())


def uncertainty(counts):
    global_gap,opt=gaps(counts)
    local_gap=counts.max(1,keepdims=True)-counts
    return (global_gap<=1).sum(1),(local_gap<=1).sum(1),opt


def validate():
    rng=np.random.default_rng(92125)
    checks=0
    for n in range(2,7):
        assignments=np.asarray(list(permutations(range(n))))
        for counts in [np.zeros((n,n),int),np.eye(n,dtype=int),*[rng.integers(0,5,(n,n)) for _ in range(3)]]:
            scores=counts[np.arange(n),assignments].sum(1)
            expect,opt=gaps(counts)
            assert opt==scores.max()
            for g in range(n):
                for c in range(n):
                    mask=assignments[:,g]==c
                    sub=np.delete(np.delete(counts,g,axis=0),c,axis=1)
                    r,v=linear_sum_assignment(sub,maximize=True)
                    assert opt-counts[g,c]-sub[r,v].sum()==expect[g,c]==opt-scores[mask].max()
                    adjusted=scores+mask
                    assert (expect[g,c]<=1)==np.any(mask&(adjusted==adjusted.max()))
                    checks+=1
    a,b,_=uncertainty(np.array([[2,0],[1,0]]))
    np.testing.assert_array_equal(a,[2,2]);np.testing.assert_array_equal(b,[1,2])
    return dict(constrained_hungarian_and_permutation_checks=checks,one_more_vote_equivalences=checks,
                global_vs_independent_counterexample=True)


if __name__=='__main__':print(validate())

ARMS=('assignment_max','row_max','assignment_pc','row_pc')
CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
PARENTS={'max':'maxherding','pc':'probcover'}
BUDGETS=tuple(range(100,1401,100))


def profiles(groups, ids, known, classes, arm):
    table=np.bincount(groups[ids].astype(np.int64)*classes+known,minlength=classes**2).reshape(classes,classes)
    assert int(table.sum())==len(ids)==len(known)
    global_w,row_w,opt=uncertainty(table)
    chosen,other=(global_w,row_w) if arm.startswith('assignment_') else (row_w,global_w)
    w=chosen[groups].astype('float64');comparison=other[groups].astype('float64')
    record=dict(previous_budget=len(ids),optimal_votes=opt,represented_groups=int((table.sum(1)>0).sum()),
        represented_classes=int((table.sum(0)>0).sum()),same_history_fraction_weight_changed=float(np.mean(chosen[groups]!=other[groups])),
        weight_range=[int(chosen.min()),int(chosen.max())],global_group_weights=global_w.tolist(),row_group_weights=row_w.tolist(),
        cluster_population=np.bincount(groups,minlength=classes).tolist(),positive_classes_per_cluster=(table>0).sum(1).tolist())
    if w.min()==w.max():w.fill(1)
    if comparison.min()==comparison.max():comparison.fill(1)
    return w,comparison,record
