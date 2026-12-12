"""Replay the real calibrated control first, changing only omega for each alternative."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

FOLDER=Path(__file__).resolve().parent
LIB=FOLDER.parent
sys.path[:0]=[str(LIB/'selection_pilot_20261212'),str(LIB/'shared_replacements_20261212')]
from bank import CACHE,SHARED,digest,validated
from acquire import selectors
from delegate import votes
from weight import score


def order(bank, graph, near, eligible, baseline, radius, base_meta, folder, arms):
    query,weighted,checks=selectors()
    edges=np.stack(graph.nonzero())
    n=len(eligible)
    assert graph.diagonal().all() and graph.shape==(n,n)
    meta=dict(bank=bank, radius=radius, arms={}, **base_meta)
    path=folder/bank/'orders'
    path.mkdir(exist_ok=True,parents=True)
    degree=graph.getnnz(axis=0)
    for m in arms:
        covered=np.zeros(n,bool)
        ids=np.empty(0,dtype=np.int64)
        trace=[]
        for b in range(0,1400,100):
            w=np.ones(n)
            if b and m.startswith('shared'):
                w=score(graph,covered,ids,near)
            elif b and m.startswith('delegate'):
                w,_=votes(degree,covered,near)
            before=checks['fallback']
            picked=np.asarray(query(None,weighted,edges,ids,w),dtype='int64')
            if m.startswith('unit') or b==0:
                np.testing.assert_array_equal(picked,baseline[b:b+100])
            covered[graph[picked].indices]=True
            ids=np.r_[ids,picked]
            trace.append(dict(budget=b+100,different=len(set(ids)-set(baseline[:b+100])),
                covered=int(covered.sum()),fallback=checks['fallback']-before))
        assert len(np.unique(ids))==1400
        rows=eligible[ids]
        np.savez_compressed(path/(m+'.npz'),local=ids,rows=rows)
        meta['arms'][m]=dict(order_sha256=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest(),
                           unit_replay=1400,trace=trace)
        print(bank,radius,m,trace[-1],'fallback',sum(t['fallback'] for t in trace),flush=True)
    (path.parent/'order_audit.json').write_text(json.dumps(meta,indent=2)+'\n')


def run(bank):
    v=validated(bank)
    _, near, raw, eligible, *_=v
    calibrated=CACHE/'calibration'/bank
    fixed=json.loads((LIB/'balanced_coverage_20261211/calibration'/bank/'geometry.json').read_text())
    archive=json.loads((SHARED/bank/'order_audit.json').read_text())
    assert all(archive[k]==fixed[k] for k in ('feature_sha256','eligible_sha256'))
    assert fixed['graph_sha256']==digest(calibrated/'graph.npz')
    graph=sparse.load_npz(calibrated/'graph.npz').astype(bool).tocsr()
    radius=max(z['radius'] for z in fixed['purity_curve'] if z['purity']>=.95)
    assert radius==fixed['radius']
    with np.load(calibrated/'orders/pc_calibrated.npz') as d:
        ref=d['local']
        np.testing.assert_array_equal(eligible[ref],d['rows'])
    meta=dict(graph_sha256=fixed['graph_sha256'],feature_sha256=fixed['feature_sha256'],
              eligible_sha256=fixed['eligible_sha256'],neighbors_sha256=archive['neighbors_sha256'],
              purity=fixed['realized_purity'],isolated=int((graph.getnnz(axis=0)==1).sum()))
    if bank=='imagenet50':
        assert radius==.65 and (graph!=raw).nnz==0
        with np.load(SHARED/bank/'orders/unit.npz') as d:
            np.testing.assert_array_equal(ref,d['local'])
        (FOLDER/bank).mkdir(exist_ok=True,parents=True)
        (FOLDER/bank/'calibration.json').write_text(json.dumps(dict(**meta,radius=radius,reused=True),indent=2)+'\n')
        return
    order(bank,graph,near,eligible,ref,radius,meta,FOLDER,('unit','shared_cal','delegate_cal'))


if __name__=='__main__':
    for bank in ('simclr','byol','imagenet50'):
        run(bank)
