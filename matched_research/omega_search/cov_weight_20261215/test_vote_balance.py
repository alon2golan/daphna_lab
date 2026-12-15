"""Small counterexamples exercise vote counting and the discount's algebra."""
import numpy as np
from scipy.sparse import csr_matrix
from represented import absent, weight
from support_mass import support,weight_fn,pilot
from peer_advantage import advantage
from beat_random import probability,count_better
from graph_vote import score_factory
from types import SimpleNamespace

def check():
    # Covers for targets 3..6 are empty, {cat}, {cat,cat}, {cat,dog}.
    mat=np.eye(7,dtype=bool)
    mat[0,[4,5,6]]=mat[1,5]=mat[2,6]=True
    g=csr_matrix(mat|mat.T)
    labels=np.array([0,0,1])
    ids=np.arange(3)
    covered=np.array([True,True,True,False,True,True,True])
    votes=np.tile([0,0,1],(7,1))
    np.testing.assert_array_equal(absent(g,ids,labels,votes,covered)[3:],[3,1,1,0])
    np.testing.assert_array_equal(absent(g,ids,labels,votes,covered,True)[3:],[3,1,0,0])
    # With one observed class missing neighbor predictions are impossible on covered targets.
    x=pilot.unit(np.random.default_rng(20).normal(size=(7,5)))
    near=np.tile([0,1,2],(7,1))
    w=weight('pc_missing_class',x,near,g,covered,None,ids,np.zeros(3,int))
    np.testing.assert_array_equal(w,3*(~covered))
    np.testing.assert_allclose(support(x,ids),np.square(x@x[ids].T).sum(1))
    np.testing.assert_array_equal(weight_fn(x)('pc_mass_plain',x,near,g,covered,None,[],[]),np.ones(7))
    # Equal similarities are half votes and cannot create a typicality preference.
    z=np.tile([1.,0.],(7,1))
    np.testing.assert_array_equal(advantage(z,near),np.full(len(z),6))
    # Check the exact random-hit probability, including ties in the Gaussian column.
    replay=SimpleNamespace(columns=np.array([0,0,1,2]),values=np.array([.8,.7,.9,.6]),
                           coverage=np.array([.7,.21,.6]))
    np.testing.assert_array_equal(count_better(replay),[1,1,0])
    np.testing.assert_allclose(probability([0,1,2,3],3,2),[0,5/9,8/9,1])
    # The normalized raw control must give exactly the original 13 votes.
    current=np.array([0,1,2,1,0,1,2])
    near=np.tile(np.arange(13)%len(x),(len(x),1))
    args=(x,near,g,covered,current,ids,labels)
    np.testing.assert_array_equal(score_factory(x)('pc_graph_unit',*args),pilot.weight('pc_every_vote',*args))
    print('Validated class sets, empty balls, duplicate classes, count cap, graph discount and tie weights.')
if __name__=='__main__':check()
