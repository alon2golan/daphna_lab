"""Replay both complete ProbCover histories, then change only their first batch."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
sys.path[:0]=[str(LIB/'selection_pilot_20261212'),str(LIB/'shared_replacements_20261212'),str(LIB)]
from bank import validated,histories,metadata,membership,SHARED,ARCHIVE
from acquire import selectors
from report import nearest
from paired_acquisition_scores import write
from weight import score


def sha(x):
    return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()


def orders(bank,near,graph,eligible):
    original=histories(bank,eligible)
    out=HERE/bank
    pins=json.loads((ARCHIVE/bank/'order_audit.json').read_text())
    assert pins['eligible_sha256']==metadata(bank)['eligible_sha256']
    with np.load(out/'orders/spectral_direct.npz') as h:
        np.testing.assert_array_equal(h['rows'],eligible[h['local']])
        assert sha(h['local'])==pins['orders']['spectral_direct']['sha256']
        start=h['local'][:100]
    edges=np.stack(graph.nonzero())
    result={}
    audit=dict(eligible_sha256=pins['eligible_sha256'],arms={},seed_sha256=sha(start))
    for method,parent in [('unit','probcover'),('shared_pc','shared_pc'),
                          ('seed_pc','probcover'),('seed_shared_pc','shared_pc')]:
        ref=original[parent]
        new=method.startswith('seed_')
        query,weighted,stats=selectors()
        ids=start.copy() if new else np.empty(0,dtype=np.int64)
        closed=np.zeros(len(eligible))
        closed[graph[ids].indices]=1
        for b in range(len(ids),1400,100):
            weights=score(graph,closed,ids,near) if b and parent=='shared_pc' else np.ones(len(eligible))
            picked=np.asarray(query(None,weighted,edges,ids,weights),dtype=np.int64)
            if not new:
                np.testing.assert_array_equal(picked,ref[b:b+100])
            closed[graph[picked].indices]=1
            ids=np.r_[ids,picked]
        assert len(set(ids))==len(ids)==1400
        result[method]=ids
        print(bank,method,'checked',len(ids),'common with parent',len(set(ids)&set(ref)),flush=True)
        row_ids=eligible[ids]
        audit['arms'][method]=dict(order_sha256=sha(row_ids),unit_replay=1400,parent=parent,
            same_first_batch=bool(np.array_equal(ids[:100],ref[:100])),fallbacks=stats['fallback'])
        if new:
            np.savez_compressed(out/'orders'/f'{method}.npz',local=ids,rows=row_ids)
    (out/'order_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return result


def run(bank):
    x,near,g,e,y,t,z=validated(bank)
    methods=orders(bank,near,g,e)
    meta=metadata(bank)
    fn=nearest()
    records=[]
    for method in ('seed_pc','seed_shared_pc'):
        ids=methods[method]
        parent=methods['unit' if method=='seed_pc' else 'shared_pc']
        nn=fn(x,t,ids)
        for k,b in enumerate(range(100,1401,100)):
            assert np.isin(nn[k],ids[:b]).all()
            for case,labels in y.items():
                records.append(dict(bank=bank,condition=case,method=method,budget=b,seed=0,
                    membership_key=membership(e[ids[:b]],labels[ids[:b]]),annotation_sha256=meta['annotations'][case][1],
                    test_count=len(t),one_nn=100*np.mean(labels[nn[k]]==z),
                    different=len(set(ids[:b])-set(parent[:b])),classes=len(np.unique(labels[ids[:b]]))))
    scores=pd.DataFrame(records)
    write(scores,HERE/bank/'local_nn.csv')
    print(scores.query("condition=='clean' and budget in [100,200,400,800,1400]")[['method','budget','one_nn','different','classes']].to_string(index=False),flush=True)


if __name__=='__main__':
    for b in sys.argv[1:]:run(b)
