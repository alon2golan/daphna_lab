"""Exact published ProbCover first round followed by per-pick or frozen Gaussian support."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

import native
import nearest
import support_run
from native import worker
from selector import Continuation,prepare as prepare_cache
from weight import radius_graph

ROOT=Path(__file__).resolve().parent
P=native.PROJECTS
PAPER=P/'cifar100_probcover_all_20261202'
PUB=P/'cifar100_published_controls_45k_20261129'
ARMS=('pc_per_pick_h','pc_frozen_h')
SCREEN=(400,800,1200,1600,2000)
native.ROOT=support_run.ROOT=ROOT
native.METHODS=ARMS
support_run.BLIND=set(ARMS)


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prepare():
    paper=load_module('released_pc_runner',PAPER/'run.py')
    eligible,_=paper.inputs()
    with np.load(PAPER/'verified.npz') as g:
        if str(g['source_sha'])!=paper.PC_SHA or str(g['edge_sha'])!=paper.sha(PAPER/'edges.npz'):
            raise ValueError('Wrong released ProbCover code or graph')
        expected=g['local_indices']
    with np.load(PAPER/'edges.npz') as g:
        edges=g['edges']
    graph=radius_graph(edges,len(eligible))
    if graph.nnz!=870672 or np.count_nonzero(graph.getnnz(axis=0)==1)<=2000:
        raise ValueError('Unverified graph or no guarantee of nonzero open support')
    released,_=paper.selectors()
    unit=np.ones(len(eligible)); history=np.empty(0,int)
    direct=np.asarray(graph.sum(axis=1)).ravel().astype(int)
    open_mask=np.ones(len(eligible),bool)
    checked=[]
    for b in range(100,2001,100):
        chosen=paper.query(released,None,edges,history,unit)
        for k,i in enumerate(chosen):
            t=len(history)+k
            if t<12 or t in (100,101,102,199):
                score=np.asarray(graph @ open_mask.astype(np.float64))
                available=np.ones(len(eligible),bool)
                available[np.r_[history,chosen[:k]]]=False
                score[~available]=-np.inf
                if int(np.argmax(score))!=i:
                    raise ValueError('Closed-form ProbCover score or tie order disagrees with released selection')
                if t==0 and not np.array_equal(score,direct):
                    raise ValueError('Initial ProbCover scores differ from radius degrees')
                checked.append(dict(position=t+1,local_index=int(i),covered_open=int(score[i]),tied_top_scores=int(np.count_nonzero(score==score[i]))))
            cols=graph.indices[graph.indptr[i]:graph.indptr[i+1]]
            open_mask[cols]=False
        history=np.r_[history,chosen]
        np.testing.assert_array_equal(history,expected[:b])
        for c in native.CONDITIONS:
            with np.load(PUB/'runs'/c/'probcover/fits'/f'{b:05d}'/'global_history.npz') as h:
                np.testing.assert_array_equal(eligible[history],h['global_rows'])
    first=history[:100]
    (ROOT/'uniform').mkdir(exist_ok=True)
    worker.study.save_npz(ROOT/'uniform/after_0000.npz',local_indices=first,global_rows=eligible[first])
    native.prepare()
    np.testing.assert_array_equal(np.load(ROOT/'inputs/eligible.npy'),eligible)
    plan=worker.checked_plan(ROOT)
    sim=worker.similarity(plan)
    digest=worker.source.read(Path(plan['geometry'])/'geometry.json')['files']['rbf']['sha256']
    cache=ROOT/'cache'
    if not (cache/'cache.json').is_file():
        prepare_cache(sim,first,cache,expected_hash=digest)
    if worker.source.read(cache/'cache.json')['rbf_sha256']!=digest:
        raise ValueError('Warm-specific sparse Gaussian kernel differs from stock')
    np.testing.assert_array_equal(np.load(cache/'first.npy'),first)
    np.testing.assert_array_equal(np.load(cache/'baseline.npy'),np.max(sim[first],axis=0))
    worker.write(ROOT/'gate.json',dict(replayed_paper_purchases=2000,conditional_archive_prefix_checks=200,
        unit_count_checks=checked,edge_count=graph.nnz,radius=.65,rbf_sha256=digest,
        first_100_sha256=hashlib.sha256(eligible[first].tobytes()).hexdigest(),paper_source_sha256=paper.PC_SHA))


def acquire(index):
    method=ARMS[index]
    source=load_module('registered_per_pick',P/'cifar100_per_pick_support_20261203/study.py')
    plan=worker.checked_plan(ROOT)
    eligible=np.load(ROOT/'inputs/eligible.npy')
    first=np.load(ROOT/'cache/first.npy')
    with np.load(PAPER/'edges.npz') as g:
        graph=radius_graph(g['edges'],len(eligible))
    geometry=source.OpenNeighbors(graph,first)
    state=Continuation(ROOT/'cache')
    history=first.copy()
    dynamic=method==ARMS[0]
    gate={}
    for b in plan['budgets'][1:]:
        weights=geometry.weights()
        chosen,gains=state.query(weights,decreasing_weights_after_pick=geometry.after_pick if dynamic else None)
        if b==200:
            matrix=worker.similarity(plan)
            if dynamic:
                probe=source.OpenNeighbors(graph,first)
                expected,score=source.exact_first_changed_score(matrix,first,chosen[0],probe.after_pick(chosen[0]))
                np.testing.assert_equal(chosen[1],expected)
                np.testing.assert_allclose(gains[1],score,rtol=2e-12,atol=1e-12)
                gate['dense_refreshed_second_pick']=int(expected)
            else:
                expected,scores=worker.study.query(matrix,first,weights)
                np.testing.assert_array_equal(chosen,expected)
                np.testing.assert_allclose(gains/(len(eligible)-len(first)),scores,rtol=2e-12,atol=1e-15)
                gate['dense_frozen_continuation_matches']=len(chosen)
            gate['first_continuation_pick']=int(chosen[0])
        if not dynamic:
            for i in chosen:
                geometry.cover(i)
        history=np.r_[history,chosen]
        if np.unique(history).size!=b:
            raise ValueError('Duplicate or missing purchases')
    out=support_run.history_file('geometry',method)
    worker.study.save_npz(out,local=history,rows=eligible[history],known=np.empty(0,dtype=int))
    worker.write(ROOT/f'gate_{method}.json',gate)


def verify_orders():
    first=np.load(ROOT/'cache/first.npy')
    rows=[]
    for arm in ARMS:
        with np.load(support_run.history_file('geometry',arm)) as h:
            np.testing.assert_array_equal(h['local'][:100],first)
            rows.append(h['local'])
    if rows[0][100]!=rows[1][100]:
        raise ValueError('Dynamic/frozen Gaussian first continuation pick differs')
    return first


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','acquire','nn','fit','collect'])
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    if a.stage=='prepare':
        prepare()
    elif a.stage=='acquire':
        acquire(a.index)
    else:
        first=verify_orders()
        support_run.SPARSE=ROOT  # The shared history validator reads this study's verified ProbCover first 100.
        if a.stage=='nn':
            plan=worker.checked_plan(ROOT)
            for i in range(len(ARMS)):
                nearest.replay(ROOT,plan,i,expected_first=first)
            nearest.collect(ROOT,plan)
        elif a.stage=='fit':
            support_run.fit(a.index,SCREEN)
        else:
            support_run.collect()
