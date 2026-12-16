"""Only the eligibility of potential centers changes after the first 100 labels."""
import hashlib
import sys

import numpy as np
import pandas as pd
import closer
from revisit import BANKS, HERE, cases, inputs, geometry, FIXED, pilot, sha, history, check, shortlist
from noise_transfer import target, score
from noise_cpu import STEPS
from transfer_cpu_report import PAIR

CANDIDATES = ['outside','separated']
METHODS = [*CANDIDATES,'pc_outside','pc_target']


def best(verbose=False):
    return shortlist(verbose, 'guard', CANDIDATES)


def choose(g,sim,threshold,ids,w,current,method):
    if not len(ids) or method=='free':
        return closer.choose(g,sim,threshold,ids,w)
    if method=='pc_outside':
        # With unit votes solely from the uncovered set, the strict closer test is redundant.
        return pilot.pick(g,np.isfinite(threshold),np.ones(len(w),np.int64),
                          forbidden=np.flatnonzero(np.isfinite(threshold)))
    return closer.choose(g,sim,threshold,ids,w,guard=method)


def acquire(x,near,g,y,parent,edges,m):
    if m=='pc_target':
        return pilot.order('pc_votes',x,x,near,g,y,parent)
    if m=='pc_outside':
        def rule(name,x,near,g,covered,current,ids,observed):
            return (~covered).astype(np.int64)
    else:
        rule=target
    return pilot.order('pc_closer_disagreement',x,x,near,g,y,parent,edges,score=rule,
                       choose=lambda *args:choose(*args,m))


def generate(b,full=False):
    x,_,_,_,y,frozen,_,near,_,ann = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,edges,parent = geometry(b,x,frozen)
    methods = [best()] if full else METHODS
    stage = 'guard_more' if full else 'guard'
    paths, rows = {}, []
    for c in y:
        if (c in cases(b)) == full:
            continue
        for m in methods:
            a = acquire(x,near,g,y[c],parent,edges,m)
            assert len(np.unique(a))==len(a)==2000
            np.testing.assert_array_equal(a[:100],parent[:100])
            if m != 'pc_target':
                edges_found = g[a][:,a].tocoo()
                earlier = edges_found.row > edges_found.col
                old = edges_found.row//100 > edges_found.col//100
                assert not np.any(old)
                if m=='separated':
                    assert not np.any(earlier & (edges_found.row>=100))
            paths[c+'_'+m] = a
            rows.append(dict(bank=b,condition=c,method=m,seed=0,order_digest=sha(a),
                             radius=FIXED[b]/1000,annotation_sha256=ann[c][1]))
        print(b,c,stage,len(rows),flush=True)
    np.savez_compressed(HERE/f'{stage}_orders_{b}.npz',**paths)
    pd.DataFrame(rows).to_csv(HERE/f'{stage}_pins_{b}.csv',index=False)


def lock(full=False):
    stem = 'guard_more' if full else 'guard'
    t = pd.concat([pd.read_csv(HERE/f'{stem}_pins_{b}.csv') for b in BANKS],ignore_index=True)
    assert len(t)==(21 if full else 32) and not t.duplicated(['bank','condition','method']).any()
    for r in t.itertuples():
        with np.load(HERE/f'{stem}_orders_{r.bank}.npz') as orders:
            assert sha(orders[r.condition+'_'+r.method])==r.order_digest
    out = t.to_csv(index=False).encode()
    p = HERE/f'{stem}_lock.csv'
    if p.exists():assert p.read_bytes()==out
    else:p.write_bytes(out)
    print(stem,'locked',len(t),hashlib.sha256(out).hexdigest())


if __name__=='__main__':
    for item in sys.argv[1:]:
        if item=='rank':
            best(True)
        elif item.startswith('valid_'):
            # Screen the two prespecified model candidates. PC controls are tested separately.
            check(item[6:],'guard',CANDIDATES)
        elif item in ['lock','more_lock']:
            lock(item!='lock')
        else:
            b=item.removeprefix('more_')
            assert b in BANKS
            generate(b,item!=b)
