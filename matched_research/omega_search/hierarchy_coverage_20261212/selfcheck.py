"""Compare the integrated formula to every cut and greedy decisions to full enumeration."""
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from acquire import trajectory
from hierarchy import Occupancy, tree

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'graph_variance_weight_20261211'))
rng=np.random.default_rng(458)
x=rng.normal(size=(123,9))
x/=np.linalg.norm(x,axis=1,keepdims=True)
t,_=tree(x,40)
state=Occupancy(t,4)
for endpoint in (10,20,30,40):
    for pick in rng.choice(len(x),size=3,replace=False):state.add(pick)
    explicit=[]
    for cut in range(4,endpoint+1):
        nodes=t['target_leaf'].copy()
        for j,node in enumerate(nodes):
            while t['parent'][node]>=0 and t['until'][t['parent'][node]]>=cut:
                node=t['parent'][node]
            nodes[j]=node
        explicit.append(~state.seen[nodes])
    mass=np.log1p(1/np.arange(4,endpoint+1))
    mass/=mass.sum()
    np.testing.assert_allclose(state.weights(endpoint,'multi'),1+mass@np.array(explicit),atol=5e-15,rtol=0)
    np.testing.assert_array_equal(state.weights(endpoint,'single'),1+explicit[int(np.sqrt(4*(endpoint+1)))-4])
g=np.exp(-np.maximum(0,2-2*x@x.T)).astype('float32')
ball=sparse.csr_matrix(g>np.exp(-.65**2))
for kind,kernel in [('probcover',ball),('maxherding',g)]:
    for mode in ['multi','single','unit']:
        selections,_=trajectory(kernel,t,4,mode,kind,40,10,brute=True)
        assert len(set(selections))==40
print('All 240 exact candidate argmax comparisons and all explicit cutoff integrations passed.')
