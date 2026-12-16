"""Evaluate the pilot and the validation-selected center eligibility rule."""
import sys
import numpy as np
import pandas as pd
from center_guard import METHODS, CANDIDATES, best
from revisit import HERE, cases, sha, inputs, geometry, FIXED, BANKS, history, CONTROL
from noise_cpu import STEPS
from noise_transfer import score
from transfer_cpu_report import PAIR
from noise_report import KEY


def get(b,c,m):
    stem = 'guard' if c in cases(b) else 'guard_more'
    pins = pd.read_csv(HERE/f'{stem}_lock.csv').set_index(['bank','condition','method'])
    with np.load(HERE/f'{stem}_orders_{b}.npz') as paths:
        ids = paths[c+'_'+m]
    r = pins.loc[b,c,m]
    assert r.order_digest==sha(ids) and r.radius==FIXED[b]/1000
    return ids,r.annotation_sha256


def fit(b):
    import local_check
    local_check.torch.set_num_threads(1)
    m = best()
    def select(bank, c, name, n, eligible, y):
        assert bank==b and name=='revisit_'+m
        return get(b,c,m)[0][:n]
    local_check.run(b,cases(b),['revisit_'+m],STEPS,external=select)


def conflicts(g,ids,observed):
    """Fraction of labeled examples with a different observed label within radius r."""
    ix = g[ids][:,ids].tocoo()
    diff = observed[ids[ix.row]] != observed[ids[ix.col]]
    return len(np.unique(ix.row[diff]))/len(ids)


def score_b(b,winner):
    x,test,truth,eligible,y,frozen,_,_,_,ann = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    g,_,_=geometry(b,x,frozen)
    rows,diagnostics = [],[]
    for c in y:
        p,old = history(b,c,'fine_pc'),history(b,c,'disagreement')
        paths = {m:history(b,c,m) for m in CONTROL}
        for m in (METHODS if c in cases(b) else [winner]):
            ids,digest = get(b,c,m)
            assert digest==ann[c][1]
            paths[m] = ids
            for r in score(b,c,m,FIXED[b],ids,p,eligible,y[c],ann,x,test,truth):
                n = r['budget']
                r['changed_disagreement'] = len(np.setdiff1d(ids[:n],old[:n]))
                rows.append(r)
        for m,ids in paths.items():
            for n in range(100,2001,100):
                diagnostics.append(dict(bank=b,condition=c,method=m,budget=n,
                                   conflict=conflicts(g,ids[:n],y[c])))
    return rows,diagnostics


def evaluate():
    runs = [score_b(b,best()) for b in BANKS]
    raw = pd.DataFrame([r for rows,_ in runs for r in rows])
    d = pd.DataFrame([r for _,diags in runs for r in diags])
    v = pd.concat([pd.read_csv(HERE/f'guard_valid_{b}.csv') for b in BANKS],ignore_index=True)
    assert len(raw)==1060 and len(raw.merge(v,on=PAIR,validate='one_to_one'))==224
    repeated = pd.read_csv(HERE/'revisit_validation.csv').merge(v,on=PAIR,validate='one_to_one')
    assert len(repeated)==448
    for h in ['one_nn','prototype']:
        np.testing.assert_allclose(repeated[h+'_x'],repeated[h+'_y'],atol=1e-6)
    v[v.method.isin(CANDIDATES)].to_csv(HERE/'guard_validation.csv',index=False,float_format='%.8f')
    raw.to_csv(HERE/'guard_trials.csv',index=False,float_format='%.7f')
    d.to_csv(HERE/'guard_conflict.csv',index=False,float_format='%.7f')
    t = pd.concat([raw,pd.read_csv(HERE/'revisit_trials.csv')])
    q = t[t.budget.le(1400)].pivot(index=KEY, columns='method', values='one_nn').dropna(subset=METHODS)
    for p in ['disagreement','fine_pc']:
        print('1NN vs.',p)
        print(q[METHODS].sub(q[p],axis=0).groupby(level=[0,1]).mean().round(3))


def neural():
    m = best()
    fits = pd.concat([pd.read_csv(HERE/b/f'human_cpu/{c}_revisit_{m}.csv') for b in BANKS for c in cases(b)])
    t = pd.read_csv(HERE/'guard_trials.csv')
    new = fits.assign(method=m).merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(new)==len(fits)==24 and new.seed.eq(0).all() and new.cpu_mlp.between(0,100).all()
    new.to_csv(HERE/'guard_mlp.csv',index=False,float_format='%.7f')
    merged = pd.concat([new,pd.read_csv(HERE/'revisit_mlp.csv')])
    for head in ['one_nn','cpu_mlp']:
        q = merged.pivot(index=KEY, columns='method', values=head)
        q['strong'] = q[['maxherding','uherding','fine_pc','previous_pc']].max(axis=1)
        print(head)
        print(q[['disagreement','strong','fine_pc']].rsub(q[m],axis=0).groupby(level=[0,1]).mean().round(2))


if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='score':
            evaluate()
        elif key=='neural':
            neural()
        elif key.startswith('fit_'):
            fit(key[4:])
        else:
            raise ValueError(key)
