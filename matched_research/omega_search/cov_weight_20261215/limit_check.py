"""Validation, paired scoring, and frozen-annotation neural replay for the capped votes."""
import sys
import pandas as pd
import numpy as np
from revisit import HERE, BANKS, sha, inputs, cases, FIXED, history, check, shortlist
from visit_limit import METHODS
from noise_cpu import STEPS
from noise_transfer import score
from transfer_cpu_report import PAIR
from noise_report import KEY


def best(verbose=False):
    return shortlist(verbose, 'limit', METHODS)


def get(b,c,m):
    p = pd.read_csv(HERE/'limit_lock.csv').set_index(['bank','condition','method'])
    with np.load(HERE/f'limit_orders_{b}.npz') as paths:
        ids = paths[c+'_'+m]
    r = p.loc[b,c,m]
    assert r.order_digest==sha(ids)
    return ids,r.annotation_sha256


def fit(b):
    import local_check
    local_check.torch.set_num_threads(1)
    m = best()
    def select(bank, c, name, n, eligible, y):
        return get(b,c,m)[0][:n]
    local_check.run(b,cases(b),['revisit_'+m],STEPS,external=select)


def score_b(b):
    x, test, truth, eligible, y, _, _, _, _, ann = inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    rows = []
    for c in cases(b):
        p = history(b,c,'fine_pc')
        old = history(b,c,'disagreement')
        np.testing.assert_array_equal(get(b,c,'uncapped')[0],old)
        for m in METHODS:
            ids, digest = get(b,c,m)
            assert ann[c][1]==digest
            for r in score(b,c,m,FIXED[b],ids,p,eligible,y[c],ann,x,test,truth):
                n = r['budget']
                r['changed_disagreement'] = len(np.setdiff1d(ids[:n],old[:n]))
                rows.append(r)
    return rows


def evaluate():
    raw = pd.DataFrame([r for b in BANKS for r in score_b(b)])
    v = pd.concat([pd.read_csv(HERE/f'limit_valid_{b}.csv') for b in BANKS],ignore_index=True)
    assert len(raw)==320 and len(raw.merge(v,on=PAIR,validate='one_to_one'))==224
    a = pd.read_csv(HERE/'revisit_validation.csv')
    repeated = a.merge(v,on=PAIR,validate='one_to_one')
    assert len(repeated)==448
    for h in ['one_nn','prototype']:
        np.testing.assert_allclose(repeated[h+'_x'],repeated[h+'_y'],atol=1e-6)
    v[v.method.isin(METHODS)].to_csv(HERE/'limit_validation.csv',index=False,float_format='%.8f')
    raw.to_csv(HERE/'limit_trials.csv',index=False,float_format='%.7f')
    t = pd.concat([raw,pd.read_csv(HERE/'revisit_trials.csv')])
    q = t[t.budget.le(1400)].pivot(index=KEY, columns='method', values='one_nn').dropna(subset=METHODS)
    for p in ['disagreement','fine_pc']:
        print('1NN vs.',p)
        print(q[METHODS].sub(q[p],axis=0).groupby(level=[0,1]).mean().round(3))


def neural():
    m = best()
    fits = pd.concat([pd.read_csv(HERE/b/f'human_cpu/{c}_revisit_{m}.csv') for b in BANKS for c in cases(b)])
    t = pd.read_csv(HERE/'limit_trials.csv')
    new = fits.assign(method=m).merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(new)==len(fits)==24 and new.seed.eq(0).all() and new.cpu_mlp.between(0,100).all()
    new.to_csv(HERE/'limit_mlp.csv',index=False,float_format='%.7f')
    merged = pd.concat([new,pd.read_csv(HERE/'revisit_mlp.csv')])
    for head in ['one_nn','cpu_mlp']:
        q = merged.pivot(index=KEY, columns='method', values=head)
        q['strong'] = q[['maxherding','uherding','fine_pc','previous_pc']].max(axis=1)
        print(head)
        print(q[['disagreement','strong','fine_pc']].rsub(q[m],axis=0).groupby(level=[0,1]).mean().round(2))


if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='rank':
            best(True)
        elif key=='score':
            evaluate()
        elif key=='neural':
            neural()
        elif key.startswith('fit_'):
            fit(key[4:])
        else:
            assert key in BANKS
            check(key,'limit',METHODS)
