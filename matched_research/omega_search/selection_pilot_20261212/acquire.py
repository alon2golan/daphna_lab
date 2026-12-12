"""Run the released ProbCover loop with a single change to its target weight."""
import ast
from contextlib import redirect_stdout
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bank import (validated, histories, digest, local, SHARED, P, HERE)
from delegate import votes, check

sys.path.insert(0,str(SHARED.parent))
from ball_vote import probcover_weighted

METHODS = ('delegate_pc','any_peer_pc')


def selectors():
    src = local(P/'cifar100_published_controls_45k_20261129/sources/prob_cover.py')
    weighted, stats = probcover_weighted(src)
    # Use only the pinned pure function for putting labeled images first.
    script = HERE.parent/'probcover_all/run.py'
    assert digest(script)=='1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17'
    tree = ast.parse(script.read_text())
    fn = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='query')
    scope = dict(SimpleNamespace=SimpleNamespace, os=os, np=np, pd=pd, redirect_stdout=redirect_stdout)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(script),'exec'),scope)
    return scope['query'], weighted, stats


def choose(graph, near, eligible, unit, name, receipt, out):
    query, weighted, stats = selectors()
    edges = np.stack(graph.nonzero())
    degree = graph.getnnz(axis=0)
    assert graph.diagonal().all() and degree.min()>=1
    n = len(eligible)
    covered = np.zeros(n, bool)
    hist = np.empty(0, dtype=np.int64)
    steps = []
    for b in range(0, 1400, 100):
        if not b or name=='unit':
            w, moved = np.ones(n), 0
        else:
            w, moved = votes(degree, covered, near, restrict=name=='delegate_pc')
        batch = np.asarray(query(None,weighted,edges,hist,w),dtype=np.int64)
        if name=='unit' or not b:
            np.testing.assert_array_equal(unit[b:b+100],batch)
        if name!='unit' and b==100:
            # Check the first potentially different choice against all single-center gains.
            gain = graph @ w
            gain[hist] = -np.inf
            assert np.isclose(gain[batch[0]],gain.max(),rtol=0,atol=1e-10)
        covered[graph[batch].indices] = True
        hist = np.r_[hist,batch]
        diff = len(set(hist)-set(unit[:b+100]))
        assert len(hist)==len(set(hist))==b+100
        steps.append(dict(budget=b+100, different=diff, moved=moved, covered=int(covered.sum())))
    assert stats['fallback']==0
    rows = eligible[hist]
    np.savez_compressed(out/'orders'/f'{name}.npz', local=hist,rows=rows)
    receipt['arms'][name] = dict(unit_replay=1400,trace=steps,
        order_sha256=hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest())
    print(out.name, name,steps[-1],flush=True)


def run(bank):
    _, near, graph, eligible, *_ = validated(bank)
    unit = histories(bank,eligible)['probcover']
    out = HERE/bank
    (out/'orders').mkdir(parents=True,exist_ok=True)
    original = json.loads((SHARED/bank/'order_audit.json').read_text())
    receipt = {**original, 'arms':{}, 'isolated':int((graph.getnnz(axis=0)==1).sum())}
    for arm in ('unit',*METHODS):
        choose(graph, near, eligible, unit, arm, receipt, out)
        (out/'order_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    assert receipt['arms']['unit']['order_sha256']==original['arms']['unit']['order_sha256']


if __name__=='__main__':
    check()
    for b in sys.argv[1:]:
        run(b)
