"""Edge-masked disagreement, the coverage bonus, and the score decomposition."""
import numpy as np
import pandas as pd
from mechanism import components
from pilot import unit, weight, HERE


def test():
    rng=np.random.default_rng(29)
    for _ in range(8):
        x=unit(rng.normal(size=(113,20)))
        near=np.argsort(-x@x.T)[:,1:14]
        selected=rng.choice(len(x),25,replace=False)
        observed=rng.integers(6,size=len(selected))
        current=(x@x[selected].T).argmax(1)
        covered=rng.random(len(x))<.65
        args=(x,near,None,covered,current,selected,observed)
        disagree=weight('pc_every_vote',*args)
        base=weight('pc_reopen_votes',*args)
        plus=weight('pc_every_plus',*args)
        np.testing.assert_array_equal(base,np.where(covered,disagree,13))
        np.testing.assert_array_equal(plus,np.where(covered,disagree,13+disagree))
    s=components(np.arange(4),np.array([0,1,2,1]),np.array([0,1,0,0]),np.array([0,0,2,0]))
    assert s==dict(semantic=50.,harm=25.,rescue=25.,exposure=50.,accuracy=50.)
    ref=pd.read_csv(HERE/'locked_scores.csv')
    grouped=ref[ref.method.ne('control060')].groupby(['bank','condition','method','budget']).one_nn.mean()
    results=pd.read_csv(HERE/'mechanism.csv').set_index(grouped.index.names).sort_index()
    assert grouped.index.equals(results.index)
    np.testing.assert_allclose(grouped,results.accuracy,rtol=0,atol=1e-5)
    np.testing.assert_allclose(results.semantic-results.harm+results.rescue,results.accuracy,atol=1e-5)
    print('Every frozen accuracy decomposes into source match, harm and rescue.')


if __name__=='__main__':test()
