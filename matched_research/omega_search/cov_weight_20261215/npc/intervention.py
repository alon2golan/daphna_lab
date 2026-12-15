"""Keep the stock NPC masks, classifier and selection loop. Replace only target counts."""
from hashlib import sha256
import inspect
import json
from pathlib import Path
import textwrap

import numpy as np

PIN = '4ec2461e21c1e8f490dccbc1892b48a740dc2ac4d99f24d5f07683af023e6a4d'


def target_weight(full, rejected, n):
    incoming = full.loc[full.x.isin(rejected), 'y'].to_numpy(dtype=np.intp)
    prior_failures = np.bincount(incoming, minlength=n)
    return np.rint(1000000 / (1 + prior_failures)).astype(np.int64)


def patch(original, trace, radius):
    src=textwrap.dedent(inspect.getsource(original))
    assert sha256(Path(inspect.getfile(original)).read_bytes()).hexdigest()==PIN
    old='degrees = np.bincount(cur_df.x, minlength=len(self.relevant_indices))'
    assert src.count(old)==1
    log=[]
    def count(npc, step, labeled, rejected, live, share):
        nonlocal w
        assert npc.cfg.NOISE.FILTERING_FN.lower()=='aum' and not npc.cfg.ACTIVE_LEARNING.NOISE_DROPOUT
        assert npc.delta_scheduler.current_delta==radius
        n=len(npc.relevant_indices)
        if step==0:
            assert np.isin(rejected,labeled).all()
            w=target_weight(npc.full_graph,rejected,n) if len(labeled)>=100 and len(rejected) else None
            reduced=int((w<1000000).sum()) if w is not None else 0
            log.append(dict(start=len(labeled),share=share,rejected=len(rejected),reweighted=reduced))
            if trace:
                tmp=trace.with_suffix('.partial')
                tmp.write_text(json.dumps(log,indent=2)+'\n')
                tmp.replace(trace)
        if w is None:
            return np.bincount(live.x,minlength=n)
        return np.bincount(live.x,weights=w[live.y.to_numpy()],minlength=n)/1000000.
    w=None
    updated=src.replace(old,'degrees = count(self, i, curr_l_set, curr_l_set_noisy, cur_df, share)')
    namespace=dict(original.__globals__,count=count)
    exec(compile(updated,'<NPC target counts discounted by previous rejections>','exec'),namespace)
    return namespace['select_samples']


def install(mode,trace,radius):
    from pycls.al.npc import NPC
    assert sha256(Path(inspect.getfile(NPC.select_samples)).read_bytes()).hexdigest()==PIN
    if mode=='discount':
        NPC.select_samples=patch(NPC.select_samples,trace,radius)
    else:
        assert mode=='unit'
