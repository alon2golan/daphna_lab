"""Change only the target vote on the existing closer ProbCover graph."""
import hashlib
import sys

import numpy as np
import pandas as pd

from evidence import BANKS, sha
from noise_transfer import HERE, FIXED, inputs, geometry, pilot, estimate
from noise_cpu import cases
from represented import absent
from grid_validation import validation

RULES = ['risk', 'free', 'half', 'count']
CONTROL = ['fine_pc', 'disagreement', 'missing_class', 'two_limit']
STEPS = range(100, 1401, 100)


def discount(rule, n, votes, e):
    if rule == 'free':
        n = np.maximum(0, n-1)
    elif rule == 'half':
        e = .5
    elif rule == 'count':
        votes = 13
    elif rule != 'risk':
        raise ValueError(rule)
    return np.rint(100000*votes*np.power(e,n)).astype(np.int64)


def targets(classes, diagnostics):
    def weight(name, x, near, g, covered, current, ids, observed):
        if not len(ids):
            return np.ones(len(x),np.int64)
        rule = name.removeprefix('pc_')
        n = np.bincount(g[ids].indices, minlength=len(x))
        assert np.array_equal(n>0, covered)
        e = 1-estimate(x[ids], observed, classes)
        votes = None
        if rule != 'count':
            _, owner = np.unique(observed, return_inverse=True)
            centers = np.zeros((int(owner.max())+1, x.shape[1]), dtype=x.dtype)
            np.add.at(centers, owner, x[ids])
            pred = (x @ pilot.unit(centers).T).argmax(1)
            votes = absent(g, ids, owner, pred[near], covered)
        out = discount(rule, n, votes, e)
        diagnostics.append(dict(budget=len(ids), method=rule, est_error=e,
                         covered_fraction=covered.mean(), revisit_share=out[covered].sum()/max(out.sum(),1)))
        return out
    return weight


def rules(stage):
    if stage=='pilot':
        return RULES
    return [shortlist()]


def conditions(b,y,stage):
    return cases(b) if stage=='pilot' else [c for c in y if c not in cases(b)]


def generate(b,stage='pilot'):
    x,_,_,_,y,frozen,_,near,z,ann = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g, edges, parent = geometry(b,x,frozen)
    paths, manifest, diagnostics = {}, [], []
    methods = rules(stage)
    for c in conditions(b,y,stage):
        for m in methods:
            aux = []
            ids = pilot.order('pc_closer_'+m, x, x, near, g, y[c], parent,
                              edges, score=targets(z.shape[1],aux))
            assert len(aux)==19 and len(set(ids))==len(ids)==2000
            np.testing.assert_array_equal(ids[:100],parent[:100])
            paths[c+'_'+m] = ids
            manifest.append(dict(bank=b,condition=c,seed=0,method=m,radius=FIXED[b]/1000,
                                 order_digest=sha(ids),annotation_sha256=ann[c][1]))
            diagnostics.extend(dict(row,condition=c,bank=b) for row in aux)
        print(b,stage,c,len(paths),flush=True)
    np.savez_compressed(HERE/f'revisit_{stage}_{b}.npz',**paths)
    pd.DataFrame(manifest).to_csv(HERE/f'revisit_{stage}_manifest_{b}.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(HERE/f'revisit_{stage}_diagnostic_{b}.csv',index=False,float_format='%.8f')


def lock(stage='pilot'):
    dfs = []
    methods = rules(stage)
    for b in BANKS:
        path = HERE/f'revisit_{stage}_{b}.npz'
        t = pd.read_csv(HERE/f'revisit_{stage}_manifest_{b}.csv')
        assert t.bank.eq(b).all() and t.radius.eq(FIXED[b]/1000).all()
        assert not t.duplicated(['condition','method']).any()
        assert set(t.method)==set(methods)
        assert len(t)==len(methods)*(len(cases(b)) if stage=='pilot' else 7)
        with np.load(path) as ids:
            for r in t.itertuples():
                assert sha(ids[r.condition+'_'+r.method])==r.order_digest
        dfs.append(t)
    blob = pd.concat(dfs,ignore_index=True).to_csv(index=False).encode()
    dest = HERE/f'revisit_{stage}_lock.csv'
    if dest.exists():
        assert dest.read_bytes()==blob
    else:
        dest.write_bytes(blob)
    print(stage,len(pd.concat(dfs)),hashlib.sha256(blob).hexdigest(),flush=True)


def history(b,c,m,stage='pilot'):
    if m in CONTROL:
        f = 'represented_'+b
    else:
        f = f'revisit_{stage}_{b}'
    with np.load(HERE/(f+'.npz')) as paths:
        return paths[c+'_'+m]


def check(b,stem="revisit", methods=RULES):
    x,_,_,eligible,y,_,_,_,z,ann = inputs(b)
    val, truth = validation(b,eligible)
    pins = pd.read_csv(HERE/('revisit_pilot_lock.csv' if stem=='revisit' else f'{stem}_lock.csv'))
    pins = pins[pins.bank.eq(b)].set_index(['condition','method'])
    rows = []
    for c in cases(b):
        for m in [*CONTROL,*methods]:
            if stem=='revisit' or m in CONTROL:
                ids = history(b,c,m)
            else:
                with np.load(HERE/f'{stem}_orders_{b}.npz') as saved:
                    ids = saved[c+'_'+m]
            if m not in CONTROL:
                pin = pins.loc[c,m]
                assert sha(ids)==pin.order_digest and pin.annotation_sha256==ann[c][1]
            sim = val @ x[ids[:1400]].T
            sums = np.zeros((z.shape[1],x.shape[1]),np.float32)
            for n in STEPS:
                sel = ids[n-100:n]
                np.add.at(sums,y[c][sel],x[sel])
                logits = val @ pilot.unit(sums).T
                logits[:,np.linalg.norm(sums,axis=1)==0] = -np.inf
                owner = ids[sim[:,:n].argmax(axis=1)]
                rows.append(dict(bank=b,condition=c,budget=n,seed=0,method=m,annotation_sha256=ann[c][1],
                        membership_key=pilot.membership(eligible[ids[:n]],y[c][ids[:n]]),
                        one_nn=100*np.mean(y[c][owner]==truth),prototype=100*np.mean(logits.argmax(1)==truth)))
        print(b,c,'validated',flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'{stem}_valid_{b}.csv',index=False,float_format='%.8f')


def shortlist(verbose=False,stem="revisit",methods=RULES):
    t = pd.concat([pd.read_csv(HERE/f'{stem}_valid_{b}.csv') for b in BANKS],ignore_index=True)
    assert len(t)==8*14*(len(methods)+len(CONTROL))
    a = t[t.condition.str.startswith('sym')]
    p = a.groupby(['bank','method'])[['one_nn','prototype']].mean().unstack()
    delta = pd.concat([p[k][methods].sub(p[k].fine_pc,axis=0) for k in ('one_nn','prototype')],
                      keys=['one_nn','prototype'])
    if verbose:
        print(delta.round(3).to_string())
        print('Shortlist',delta.min().idxmax())
    return delta.min().idxmax()


if __name__=='__main__':
    for item in sys.argv[1:]:
        if item=='rank':
            shortlist(True)
        elif item in ('lock','full_lock'):
            lock('pilot' if item=='lock' else 'full')
        elif item.startswith('valid_'):
            check(item[6:])
        else:
            b = item.removeprefix('full_')
            assert b in BANKS
            generate(b,'full' if b!=item else 'pilot')
