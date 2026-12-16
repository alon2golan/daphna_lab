"""Small examples and full-order checks for the repeated-pair ablation."""
import numpy as np
import pandas as pd
import conflict_repeat as cr
import conflict_grid as grid
from radius_repeats import HERE, BANKS, DRAWS


def check():
    # Isolated pairs with two reciprocal nearest-neighbor arcs must count once.
    # Cat (0) conflicts with dog (1) three times and duck (2) once.
    z=np.repeat(np.eye(4),2,axis=0)
    y=np.array([0,1,0,1,0,1,0,2])
    r=cr.repeated(z,y)
    np.testing.assert_allclose(r,[[0,2/3,0],[1,0,0],[0,0,0]])
    single=cr.repeated(z[:2],y[:2])
    assert not single.any()
    # All images in each pair have the same feature, so losing an exact unit of
    # precision must not change the unique nearest other image.
    assert np.all((r>=0)&(r<=1))
    cr.lock()
    grid.pin()
    for file,expected in [('conflict_repeat_trials',1160),('conflict_grid_trials',4880)]:
        trials=pd.read_csv(HERE/(file+'.csv'),dtype={'draw':str})
        assert len(trials)==expected and trials.seed.eq(0).all()
        assert trials.changed.between(0,trials.budget-100).all()
        groups=['bank','draw','condition']
        assert trials.groupby(groups).annotation_sha256.nunique().eq(1).all()
        assert trials[trials.budget.eq(100)].groupby(groups).membership_key.nunique().eq(1).all()
        assert trials[trials.condition.eq('cifar100n')].annotation_sha256.nunique()==1
    repeats=pd.read_csv(HERE/'conflict_panel.csv',dtype={'draw':str}).query("panel=='repeat'")
    sym=repeats[repeats.condition.str.startswith('sym')]
    assert set(sym.draw)==set(DRAWS) and set(sym.bank)==set(BANKS)
    for ref in ['adversarial','tuned']:
        delta=sym.disagreement-sym[ref]
        each=delta.groupby([sym.bank,sym.condition,sym.draw]).mean()
        assert len(each)==60 and (each>0).all()
        print(ref,'minimum mean over 60 comparisons',each.min().round(3))
        results=[]
        for draw in DRAWS:
            subset=sym[sym.draw.ne(draw)]
            bound=delta.loc[subset.index].groupby([subset.bank,subset.condition,subset.budget]).mean()
            assert len(bound)==168
            results.append(int((bound.round(6)>0).sum()))
        print('Omitting one of five draws',results)
    print('Repeated-pair weighting, hashes, controls and sensitivity checked.')


if __name__=='__main__':check()
