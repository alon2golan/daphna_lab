"""Independent full CIFAR SimCLR noise draw, with the same global/row/parent design."""
import ast
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

from assignment import ARMS,BUDGETS,CASES,PARENTS,profiles,validate

HERE=Path(__file__).resolve().parent
OUT=HERE/'fresh_simclr'
P=HERE.parent
sys.path.insert(0,str(P/'prototype_jackknife_20261212'))
from orders import DATA,checked_inputs,gaussian_batch,publish,sha
sys.path.insert(0,str(P/'graph_variance_weight_20261211/local_simclr'))
from select_local import release_query


def write(path,value):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def setup(family):
    receipt=json.loads((P/'directional_label_weight_20261212/fresh_simclr/replay.json').read_text())
    parent=PARENTS[family];src=DATA/'orders'/(parent+'.npy')
    assert sha(src)==receipt['parents'][parent]['order_sha256']
    raw=np.load(src)
    if family=='pc':
        path=Path('/private/tmp/directional-label-simclr-20261212/balls.npz')
        assert sha(path)==receipt['ball_sha256']
        pairs=np.asarray(sparse.load_npz(path).nonzero())
        support=P/'probcover_all/run.py'
        assert sha(support)=='1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17'
        source=support.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='query')
        namespace=dict(np=np,pd=pd,SimpleNamespace=SimpleNamespace,os=os,redirect_stdout=redirect_stdout)
        exec(compile(ast.get_source_segment(source,node),str(support),'exec'),namespace)
        old,new=release_query();obj=SimpleNamespace(select_samples=old)
        def initial():return None
        def query(ids,w,state):
            return np.asarray(namespace['query'](obj,new,pairs,ids,w),dtype=int)
        def first(n):
            return namespace['query'](obj,None,pairs,np.empty(0,int),np.ones(n))
    else:
        kernel=np.load(DATA/'kernel.npy',mmap_mode='r');edges=sparse.load_npz(DATA/'unit_positive_edges.npz')
        def initial():return kernel[raw[:100]].max(0).astype(float)
        def query(ids,w,state):return np.asarray(gaussian_batch(edges,state,ids.tolist(),w,100))
        def first(n):
            return np.asarray(gaussian_batch(kernel,np.zeros(n),[],np.ones(n),100))
    return raw,initial,query,first


def run(arm):
    rows,cases=checked_inputs();classes=100
    assert len(rows)==45000
    family=arm.rsplit('_',1)[1]
    raw,initial,query,first=setup(family)
    data=OUT/'partition.npz';proof=json.loads((OUT/'partition.json').read_text())
    assert sha(data)==proof['file_sha256']
    with np.load(data) as z:
        groups=z['groups'];np.testing.assert_array_equal(rows,z['eligible'])
    if arm.startswith('assignment_'):
        np.testing.assert_array_equal(first(len(rows)),raw[:100])
        state=initial();ones=np.ones(len(rows))
        for b in BUDGETS[:-1]:
            np.testing.assert_array_equal(query(raw[:b],ones,state),raw[b:b+100])
        write(OUT/(family+'_replay.json'),dict(ordered_unit_replay=1400,geometry_parent=PARENTS[family],
              parent_order_sha256=sha(DATA/'orders'/(PARENTS[family]+'.npy')),formula_checks=validate()))
    for case in CASES:
        draw,pin,annotations=cases[case]
        dest=OUT/'orders'/f'{case}_{arm}.npz';tracefile=OUT/'traces'/f'{case}_{arm}.json'
        if dest.exists() and tracefile.exists():continue
        ids=raw[:100].copy()
        known=annotations[ids]
        state=initial();traces=[]
        for b in BUDGETS[:-1]:
            w,other,line=profiles(groups,ids,known,classes,arm)
            alt=query(ids,other,None if state is None else state.copy()) if b in (100,700,1300) else None
            extra=query(ids,w,state)
            assert len(extra)==len(np.unique(extra))==100 and not np.isin(extra,ids).any()
            if alt is not None:line['same_history_ablation_batch_overlap']=len(np.intersect1d(extra,alt))
            ids=np.r_[ids,extra]
            known=np.r_[known,annotations[extra]]
            line['overlap_with_direct_parent']=len(np.intersect1d(ids,raw[:len(ids)]))
            traces.append(line)
        np.testing.assert_array_equal(known,annotations[ids])
        tracefile.parent.mkdir(exist_ok=True)
        write(tracefile,traces)
        dest.parent.mkdir(exist_ok=True)
        publish(dest,ids,rows,annotations)
        print(arm,case,len(ids),flush=True)


if __name__=='__main__':run(sys.argv[1])
