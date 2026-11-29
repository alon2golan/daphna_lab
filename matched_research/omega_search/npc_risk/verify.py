"""Compare the actual released selection function with the unit-valued intervention."""
import argparse
import ast
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace as O

import numpy as np
import pandas as pd
from rule import NPC_SHA,patched,target_degrees


def execute(args):
    source=args.npc.read_bytes()
    assert hashlib.sha256(source).hexdigest()==NPC_SHA
    cls=next(node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name=="NPC")
    methods={x.name:x for x in cls.body if isinstance(x,ast.FunctionDef)}
    ns=dict(np=np,deepcopy=deepcopy,logger=logging.getLogger("verification"))
    for name in ("_divide_budget","select_samples"):
        exec(compile(ast.Module(body=[methods[name]],type_ignores=[]),str(args.npc),"exec"),ns)
    original=ns["select_samples"]
    fix=patched(ast.get_source_segment(source.decode(),methods["select_samples"],padded=True),ns,lambda self:np.ones(len(self.relevant_indices)))
    elig=np.load(args.eligible)
    idx=np.full(50000,-1);idx[elig]=np.arange(len(elig))
    with np.load(args.graph) as g:
        coords=np.repeat(np.arange(50000),np.diff(g["indptr"]))
        xs=idx[coords];ys=idx[g["idx"]]
    mask=(xs>=0)&(ys>=0)
    xs,ys=xs[mask],ys[mask]
    prior=np.load(args.history/"b100.npz")
    after=np.load(args.history/"b200.npz")
    cfg=O(NOISE=O(FILTERING_FN="aum"),MODEL=O(NUM_CLASSES=100),ACTIVE_LEARNING=O(NOISE_DROPOUT=False))
    # Released AUM is called only after all 100 choices, once per share. Its
    # value here cannot affect this batch's selected rows. The next replay
    # independently uses the real AUM mask saved in the native checkpoint.
    lnl=O(identify_noisy_samples=lambda l_set,u_set:(np.ones(len(l_set),bool),None,None),
          is_clean=np.ones(len(elig),bool),calc_noise_metrics=lambda a,b:[0]*9)
    case=[]
    for b in (0,100):
        local=idx[prior["global_rows"]] if b else np.empty(0,dtype=int)
        kept=prior["kept"] if b else np.empty(0,dtype=bool)
        relevant=np.r_[local[kept],local[~kept],np.setdiff1d(np.arange(len(elig)),local)]
        order=np.argsort(relevant)
        npc=O(l_set_clean=local[kept],l_set_noisy=local[~kept],budget_size=100,cfg=cfg,lnl_obj=lnl,
              u_set=np.setdiff1d(np.arange(len(elig)),local),relevant_indices=relevant,
              full_graph=pd.DataFrame(dict(x=order[xs],y=order[ys])),
              delta_scheduler=O(current_delta=.65,update_delta=lambda *a,**k:.65))
        npc._divide_budget=lambda:ns["_divide_budget"](npc)
        if b==0:
            np.random.seed(0)
        else:
            alg,keys,pos,has,cached=json.loads((args.history/"rng100.json").read_text())
            np.random.set_state((alg,np.asarray(keys,dtype=np.uint32),pos,has,cached))
        state=np.random.get_state()
        with redirect_stdout(io.StringIO()):
            official=original(npc)
            np.random.set_state(state)
            identical=fix(npc)
        np.testing.assert_equal(official,identical)
        truth=(prior["global_rows"] if b==0 else after["global_rows"][100:])
        matched=np.array_equal(elig[official[0]],truth)
        case.append(dict(already_acquired=b,ordered_identity=True,identical_to_export=bool(matched),
                         match_count=int(np.sum(elig[official[0]]==truth)),count=100))
    assert all(item["identical_to_export"] for item in case),case
    # Nonempty graph with no uncovered positive-weight target.
    frame=pd.DataFrame(dict(x=[0,1,2],y=[0,0,0]))
    np.testing.assert_array_equal(target_degrees(frame,np.zeros(3),np.array([2])),[1,1,1])
    print(json.dumps(dict(checks=case,zero_mass_fallback=True),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("npc","graph","eligible","history"):p.add_argument(name,type=Path)
    execute(p.parse_args())
