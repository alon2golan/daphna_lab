"""Compute the exact paired 1NN grid on direct transfers and inspect the proxy after locking."""
import sys
import numpy as np
import pandas as pd

from peer_diversity import (ALL, BANKS, KEY, PAIR, HERE, RULES, PATH, PURE, pilot, inputs, prefix,
                            stats, comparisons, lock)


def measure(bank,study,rules):
    x,test,truth,e,y,_,_,_,_,annotations = inputs(bank)
    assert bank=='imagenet50' or 'cifar100n' in y
    sequences=np.load(HERE/f'{study}_{bank}.npz')
    rows=[]
    for family in PURE:
        parent=sequences[f'{family}_unit']
        for m in ['unit',*rules]:
            a=sequences[f'{family}_{m}']
            sim=test@x[a].T
            for n in range(100,2001,100):
                ids=a[:n]
                nearest=ids[sim[:,:n].argmax(axis=1)]
                changes=len(np.setdiff1d(ids,parent[:n]))
                for c,v in y.items():
                    rows.append(dict(bank=bank,condition=c,kernel=family,method=m,budget=n,seed=0,
                                annotation_sha256=annotations[c][1],membership_key=pilot.membership(e[ids],v[ids]),
                                one_nn=100*np.mean(v[nearest]==truth),changed=changes))
    return rows


def transfers(route=False):
    study=prefix(True,route)
    rules=PATH if route else RULES
    t=pd.DataFrame([row for b in BANKS for row in measure(b,study,rules)])
    assert len(t)==5220 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert t.changed.between(0,t.budget-np.where(t.kernel.eq('pc'),0,100)).all()
    old=pd.read_csv(HERE/'mass_direct_trials.csv').query("method=='unit'")
    copies=old[old.kernel.eq('pc')].assign(kernel='pc100')
    check=t.merge(pd.concat([old,copies]),on=PAIR+['kernel'],validate='one_to_one')
    assert len(check)==1740
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1.e-6)
    base=comparisons()
    refs=['maxherding','uherding','published','fine_pc','originals','with_npc','extended','budget_oracle']
    results=[]
    for k in PURE:
        a=t[t.kernel.eq(k)].pivot(index=KEY,columns='method',values='one_nn').reset_index()
        a=a.merge(base[KEY+refs],on=KEY,validate='one_to_one')
        assert len(a)==580
        np.testing.assert_allclose(a.unit,a.maxherding if k=='mh' else a.fine_pc,atol=1.e-6)
        results.extend(dict(line,kernel=k) for line in stats(a,'1NN',rules,['unit',*refs],[1400,2000]))
    scores=pd.DataFrame(results)
    t.to_csv(HERE/f'{study}_trials.csv',index=False,float_format='%.7f')
    scores.to_csv(HERE/f'{study}_summary.csv',index=False,float_format='%.7f')
    print(scores.query("limit==1400 and condition=='clean' and reference in ['unit','originals']").pivot(
        index=['kernel','method','bank'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


def audit():
    rows=[]
    for bank in ALL:
        _,_,_,_,y,_,_,near,_,_=inputs(bank)
        paths=np.load(HERE/f'peer_diversity_{bank}.npz')
        q=paths['q']
        i,j=np.triu_indices(near.shape[1],1)
        for c in (['clean'] if bank=='imagenet50' else ['clean','cifar100n']):
            observed=y[c][near]
            agreement=(observed[:,i]==observed[:,j]).mean(axis=1)
            for m in ['all','instantf',*RULES]:
                ix=np.arange(len(q)) if m=='all' else paths[m][:1400]
                rows.append(dict(bank=bank,condition=c,method=m,images=len(ix),q_mean=q[ix].mean(),
                                 empirical=agreement[ix].mean(),correlation=np.corrcoef(q[ix],agreement[ix])[0,1],
                                 agreement_low=agreement[ix[np.argsort(q[ix])[:len(ix)//5]]].mean(),
                                 agreement_high=agreement[ix[np.argsort(q[ix])[-(len(ix)//5):]]].mean()))
    t=pd.DataFrame(rows)
    t.to_csv(HERE/'peer_diversity_audit.csv',index=False,float_format='%.7f')
    print(t.query("condition=='clean' and method=='all'").round(3).to_string(index=False))


if __name__=='__main__':
    route=sys.argv[1:]==['route']
    lock(False,route)
    lock(True,route)
    transfers(route)
    if not route:audit()
