"""Two annotation replicates, frozen before these acquisitions. Unit and max orders are geometric."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

import pilot
from pilot import HERE, BASE, ABL, validated, unit, membership, order, digest
from fresh_inputs import CACHE, DRAWS, BANKS, SYMMETRIC, U, locations

import sys
FOLLOW = '--discount' in sys.argv
METHODS = ['pc_every_decay','pc_reopen_decay'] if FOLLOW else ['pc_every_vote','pc_reopen_direct']
RUN = 'discount_repeats' if FOLLOW else 'repeats'
TAG = 'discount' if FOLLOW else 'confirmation'
if '--closer' in sys.argv:
    assert not FOLLOW
    METHODS=['pc_closer_every_vote','pc_closer_every_decay']
    TAG,RUN='closer','closer_repeats'
if '--owners' in sys.argv:
    assert not FOLLOW and '--closer' not in sys.argv
    METHODS=['pc_closer_every_holdout','pc_closer_every_local_vote']
    TAG,RUN='owners','owner_repeats'
if '--reach' in sys.argv:
    assert not FOLLOW and '--owners' not in sys.argv and '--closer' not in sys.argv
    METHODS=['pc_closer_reopen_votes','pc_closer_every_plus']
    TAG,RUN='reach','reach_repeats'
PANEL = BASE/'prototype_paper_controls_20261211/fresh_common_heads.csv'
HORIZON = range(100,1401,100)


def score(ids,y,x,test,truth):
    index=(test @ x[ids].T).argmax(1)
    return np.mean(y[ids[index]]==truth)*100


def npc_history(folder,y):
    previous = np.empty(0, int)
    for b in HORIZON:
        stem=folder/'fits'/f'{b:05d}'
        meta=json.loads((stem/'baseline_result.json').read_text())
        assert digest(stem/'fit_inputs.npz')==meta['fit_inputs_sha256']
        with np.load(stem/'fit_inputs.npz') as fit:
            ids, known, keep = (fit[k] for k in ('acquired_indices','observed_labels','base_keep'))
        assert keep.dtype==np.bool_ and keep.sum()==meta['kept']>0
        np.testing.assert_array_equal(ids[:-100],previous)
        assert len(np.unique(ids))==len(ids)==b and ids.min()>=0 and ids.max()<len(y)
        np.testing.assert_array_equal(known,y[ids])
        previous=ids
        yield b, ids[keep]


def run(bank):
    raw,near,g,eligible,labels,test,truth=validated(bank)
    x,queries=unit(raw),unit(test)
    if bank=='imagenet50':
        graph = pilot.CACHE/'radius_screen_20261212/imagenet50/pc_r085/graph.npz'
        assert digest(graph)==pilot.R85
        g=load_npz(graph).astype(bool).tocsr()
    g.sort_indices()
    assert (g!=g.T).nnz==0 and g.diagonal().all()
    old=pd.read_csv(PANEL)
    edges=None
    if TAG in ('closer','owners','reach'):
        import closer
        edges=closer.distances(bank,g,x)
    if TAG == 'owners':
        transformed=unit(np.load(ABL/'class_metric/cache'/bank/'L_unit_x.npy'))
    out=HERE/RUN/bank
    out.mkdir(exist_ok=True,parents=True)
    fixed={m:np.load(ABL/'long_grid/orders'/bank/f'{m}.npz')['ids'][:2000] for m in ('maxherding','probcover')}
    # CIFAR-100N is one fixed vector. Run it once and require identity to the primary human controls.
    cases=[(str(d),c) for d in DRAWS for c in SYMMETRIC]
    if bank!='imagenet50':
        cases.insert(0,('fixed','cifar100n'))
    for draw,c in cases:
        f=out/f'{draw}_{c}.csv'
        if f.exists():
            continue
        orders=fixed.copy()
        if draw=='fixed':
            y=labels[c]
            sha=pilot.metadata(bank)['annotations'][c][1]
        else:
            d=int(draw)
            selection=old[(old.bank==bank)&(old.draw==d)&(old.condition==c)]
            vector,orders_path,history=locations(d,bank,c)
            sha=digest(CACHE/vector)
            assert len(selection)==28 and selection.annotation_sha256.eq(sha).all()
            full=np.load(CACHE/vector)
            assert full.shape==np.load(pilot.local(pilot.CASE[bank][1]),mmap_mode='r').shape[:1]
            y=full[eligible]
            assert not np.array_equal(y,labels[c])
            for m in U:
                with np.load(CACHE/orders_path/f'{m}.npz') as h:
                    ids=h['local']
                    np.testing.assert_array_equal(h['rows'],eligible[ids])
                    np.testing.assert_array_equal(h['known'],y[ids])
                assert len(np.unique(ids))==len(ids)==1400 and ids.min()>=0 and ids.max()<len(x)
                for r in selection[selection.method==m].itertuples():
                    assert membership(eligible[ids[:r.budget]],y[ids[:r.budget]])==r.membership_key
                orders[m]=ids
        for m in METHODS:
            z=transformed if 'local' in m else x
            ids=order(m,x,z,near,g,y,fixed['probcover'],edges)
            if draw=='fixed':
                np.testing.assert_array_equal(ids,np.load(HERE/bank/'orders'/c/f'{m}.npz')['local'])
            orders[m]=ids
        rows=[]
        def append(m,b,ids,acc):
            rows.append(dict(bank=bank,draw=draw,condition=c,method=m,budget=b,seed=0,one_nn=acc,
                             annotation_sha256=sha,membership_key=membership(eligible[ids],y[ids]),fitted=len(ids)))
        for m,ids in orders.items():
            sim=queries @ x[ids[:1400]].T
            for b in HORIZON:
                append(m,b,ids[:b],100*np.mean(y[ids[sim[:,:b].argmax(1)]]==truth))
        if draw!='fixed':
            for b,ids in npc_history(CACHE/history,y):
                append('npc',b,ids,score(ids,y,x,queries,truth))
        np.savez_compressed(f.with_suffix('.npz'),**{m:orders[m][:1400] for m in METHODS})
        pd.DataFrame(rows).to_csv(f,index=False,float_format='%.7f')
        print(bank,draw,c,len(rows),flush=True)


def collect():
    frame=pd.concat([pd.read_csv(p) for p in sorted((HERE/RUN).glob('*/*.csv'))])
    synth=frame[frame.condition!='cifar100n']
    assert len(synth)==len(DRAWS)*len(BANKS)*len(SYMMETRIC)*7*14
    assert synth.groupby(['draw','bank','condition']).annotation_sha256.nunique().eq(1).all()
    assert synth.groupby(['bank','condition']).annotation_sha256.nunique().eq(2).all()
    assert synth[synth.bank!='imagenet50'].groupby(['draw','condition']).annotation_sha256.nunique().eq(1).all()
    scores=synth.pivot(index=['bank','condition','budget','draw'],columns='method',values='one_nn')
    assert scores.notna().all().all()
    three=['maxherding','probcover','uherding']
    scores['best3']=scores[three].max(axis=1)
    scores['with_published']=scores[three+['released_uherding']].max(axis=1)
    scores['all']=scores[three+['released_uherding','npc']].max(axis=1)
    diff=[]
    for m in METHODS:
        for r in [*three,'released_uherding','npc','best3','with_published','all']:
            gain=(scores[m]-scores[r]).groupby(level=[0,1,2]).mean().round(6)
            diff.append(gain.rename('gain').reset_index().assign(method=m,reference=r))
    pairs=pd.concat(diff,ignore_index=True)
    table=pairs.assign(win=pairs.gain>0,tie=pairs.gain==0).groupby(['bank','condition','method','reference']).agg(
        wins=('win','sum'),ties=('tie','sum'),mean_pp=('gain','mean')).reset_index()
    table.to_csv(HERE/f'{TAG}.csv',index=False,float_format='%.6f')
    frame.to_csv(HERE/f'{TAG}_scores.csv',index=False,float_format='%.6f')
    print(table[table.reference=='best3'].round(2).to_string(index=False))


if __name__=='__main__':
    if '--bank' in sys.argv:
        run(sys.argv[sys.argv.index('--bank')+1])
    else:
        for b in BANKS:
            run(b)
        collect()
