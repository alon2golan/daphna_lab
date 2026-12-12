import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import numpy as np

PIN='4ec2461e21c1e8f490dccbc1892b48a740dc2ac4d99f24d5f07683af023e6a4d'


def provisional(edges, blocked, count, n, random_state):
    rng=np.random.RandomState()
    rng.set_state(random_state)
    picked=[]
    forbidden=np.zeros(n,dtype=bool)
    forbidden[blocked]=True
    for _ in range(count):
        degrees=np.bincount(edges.x,minlength=n)
        degrees[forbidden]=-1
        idx=int(rng.choice(np.flatnonzero(degrees==degrees.max())))
        picked.append(idx)
        forbidden[idx]=True
        new=edges.y[edges.x==idx].to_numpy()
        edges=edges[~np.isin(edges.y,new)]
    return np.array(picked,dtype=int)


def local_votes(kernel,near,centers):
    winner=np.full(len(near),-1,dtype=np.int32)
    best=np.full(len(near),-np.inf,dtype=kernel.dtype)
    target=np.arange(len(near))
    for off in range(0,len(centers),20):
        ids=np.asarray(centers[off:off+20],dtype=int)
        scores=kernel[ids]
        positions=scores.argmax(0)
        value=scores[positions,target]
        better=value>best
        winner[better]=ids[positions[better]]
        best[better]=value[better]
    assert (winner>=0).all()
    return 1+np.sum(winner[near]==winner[:,None],axis=1)


def install(kernel,near,mode,trace):
    from pycls.al.npc import NPC
    original=NPC.select_samples
    assert hashlib.sha256(Path(inspect.getfile(original)).read_bytes()).hexdigest()==PIN
    src=textwrap.dedent(inspect.getsource(original))
    original_degree='degrees = np.bincount(cur_df.x, minlength=len(self.relevant_indices))'
    finish='        selected.extend(selected_j)'
    assert src.count(original_degree)==src.count(finish)==1
    records=[]
    validated=False
    def votes(npc, graph, labeled, kept, share):
        nonlocal validated
        assert not npc.cfg.ACTIVE_LEARNING.NOISE_DROPOUT and npc.delta_scheduler.current_delta==.65
        assert npc.cfg.NOISE.FILTERING_FN.lower()!='ideal'
        rel=np.asarray(npc.relevant_indices,dtype=int)
        assert len(rel)==len(kernel) and np.array_equal(np.sort(rel),np.arange(len(rel)))
        if not validated:
            probe=np.linspace(0,len(rel)-1,13,dtype=int)
            z=np.asarray(npc.all_features[probe],dtype=float)
            z/=np.linalg.norm(z,axis=1,keepdims=True)
            g=np.exp(-np.square(z[:,None]-z[None,:]).sum(-1))
            np.testing.assert_allclose(kernel[np.ix_(probe,probe)],g,rtol=1e-5,atol=2e-6)
            validated=True
        draft=provisional(graph,np.asarray(labeled,dtype=int),share,len(rel),np.random.get_state())
        if mode=='unit':
            weight=np.ones(len(rel),dtype=int)
        else:
            centers=rel[np.r_[np.asarray(kept,dtype=int),draft]]
            assert len(np.unique(centers))==len(centers)
            weight=local_votes(kernel,near,centers)[rel]
        return draft,weight
    def audit(previous,draft,actual,weight):
        if mode=='unit':np.testing.assert_array_equal(draft,actual)
        records.append(dict(labeled_before=previous,share=len(actual),overlap=len(np.intersect1d(draft,actual)),
                            exact=bool(np.array_equal(draft,actual)),mean_votes=float(np.mean(weight))))
        pending=trace.with_suffix('.pending');pending.write_text(json.dumps(records,indent=2)+'\n');pending.replace(trace)
    src=src.replace(original_degree,'if i == 0:\n                draft, weight = votes(self, cur_df, curr_l_set, curr_l_set_clean, share)\n            degrees = np.bincount(cur_df.x, weights=weight[cur_df.y.to_numpy()], minlength=len(self.relevant_indices))')
    src=src.replace(finish,'        audit(len(initial_l_set)+len(selected),draft,selected_j,weight)\n'+finish)
    namespace=dict(original.__globals__,votes=votes,audit=audit)
    exec(compile(src,'<published NPC with audited target agreement>','exec'),namespace)
    NPC.select_samples=namespace['select_samples']
