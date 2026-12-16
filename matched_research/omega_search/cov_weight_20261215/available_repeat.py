"""Repeat the four starting-batch and disagreement cells on five archived annotations."""
import sys

import numpy as np
import pandas as pd
from available_start import HERE, BANKS, inputs, geometry, pilot, picker, start_picker, BASE, ARMS
from fresh import PANEL, npc_history
from fresh_inputs import DRAWS, SYMMETRIC, U, CACHE, locations
from fresh_gap import DRAWS as EXTRA, RADII, annotated, digest_array


def plans(b):
    if b!='imagenet50':yield 0,'cifar100n'
    for d in (*DRAWS,*EXTRA):
        for c in SYMMETRIC:yield d,c


def condition(b,d,c,y,e,ann):
    if not d:return y[c],ann[c][1]
    if d in DRAWS:
        path=CACHE/locations(d,b,c)[0]
        full=np.load(path)
        sha=pilot.digest(path)
        old=pd.read_csv(PANEL)
        match=old[old.bank.eq(b)&old.draw.eq(d)&old.condition.eq(c)]
        assert len(match)==28 and match.annotation_sha256.eq(sha).all()
    else:
        clean=np.load(pilot.local(ann['clean'][0]))
        np.testing.assert_array_equal(annotated(b,clean,c,0)[e],y[c])
        full=annotated(b,clean,c,d)
        sha=digest_array(full)
        old=pd.read_csv(HERE/f'gap_draws_{b}.csv')
        match=old[old.draw.eq(d)&old.condition.eq(c)]
        assert len(match)==160 and match.annotation_sha256.eq(sha).all()
    assert not np.array_equal(full[e],y[c])
    return full[e],sha


def build(b):
    x,_,_,e,y,ball,_,near,_,ann=inputs(b)
    assert b in BANKS and (b=='imagenet50' or 'cifar100n' in y)
    g,edges,base=geometry(b,x,ball)
    mix=np.load(HERE/f'peer_diversity_{b}.npz')['instantf'][:100]
    gap=np.load(HERE/f'gap_draws_{b}.npz')
    original=np.load(HERE/f'available_{b}.npz')
    second=np.load(HERE/f'available_mix_{b}.npz')
    paths={}
    for d,c in plans(b):
        v,_=condition(b,d,c,y,e,ann)
        for m in [*BASE,*ARMS]:
            start=mix if m in ARMS else base[:100]
            if d in EXTRA and m==BASE[0]:
                ids=gap[f'{d}_{c}_disagreement']
            else:
                choose=start_picker(start,m.removeprefix('mix_'))
                ids=pilot.order('pc_closer_every_vote',x,x,near,g,v,start,edges,choose=choose)
            assert len(np.unique(ids))==len(ids)==2000
            np.testing.assert_array_equal(ids[:100],start)
            if not d:np.testing.assert_array_equal(ids,(second if m in ARMS else original)[c+'_'+m])
            paths[f'{d}_{c}_{m}']=ids
        print(b,d,c,flush=True)
    out=HERE/f'available_repeat_{b}.npz'
    if out.exists():
        stored=np.load(out)
        for k,a in paths.items():np.testing.assert_array_equal(a,stored[k])
    else:np.savez_compressed(out,**paths)


if __name__=='__main__':build(sys.argv[1])
