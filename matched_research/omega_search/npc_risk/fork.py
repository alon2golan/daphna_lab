"""Score one alternative 100-label purchase from each verified native NPC history."""
import argparse
import ast
import csv
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace as O
import numpy as np
import pandas as pd
from rule import NPC_SHA,patched
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"weights"))
from weights import rank_probabilities
from pilot import load_inputs


def run(args):
    source=args.npc.read_bytes()
    assert hashlib.sha256(source).hexdigest()==NPC_SHA
    cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=="NPC")
    methods={x.name:x for x in cls.body if isinstance(x,ast.FunctionDef)}
    ns=dict(np=np,deepcopy=deepcopy,logger=logging.getLogger("forks"))
    for name in ("_divide_budget","select_samples"):
        exec(compile(ast.Module(body=[methods[name]],type_ignores=[]),str(args.npc),"exec"),ns)
    text=ast.get_source_segment(source.decode(),methods["select_samples"],padded=True)
    eligible=np.load(args.archive/"inputs/eligible.npy")
    ids=np.full(50000,-1);ids[eligible]=np.arange(len(eligible))
    with np.load(args.graph) as g:
        x=ids[np.repeat(np.arange(50000),np.diff(g["indptr"]))]
        y=ids[g["idx"]]
    okay=(x>=0)&(y>=0)
    x,y=x[okay],y[okay]
    z,t,truth,labels=load_inputs(args.bank,args.archive,args.human)
    cfg=O(NOISE=O(FILTERING_FN="aum"),MODEL=O(NUM_CLASSES=100),ACTIVE_LEARNING=O(NOISE_DROPOUT=False))
    # Only the resulting 100 queries are evaluated. The outer caller would run
    # AUM after buying these. No hypothetical AUM outcome enters the fork.
    lnl=O(identify_noisy_samples=lambda l_set,u_set:(np.ones(len(l_set),bool),None,None),
          is_clean=np.ones(len(eligible),bool),calc_noise_metrics=lambda a,b:[0]*9)
    with args.output.open("w",newline="",buffering=1) as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("condition","budget","method","one_nn","overlap_next_100"))
        for row in json.loads(args.snapshots.read_text()):
            cond=row["condition"]
            all_y=labels[cond]
            global_rows=np.asarray(row["global_rows"])
            local=ids[global_rows]
            kept=np.asarray(row["kept"])
            assert np.all(local>=0) and np.array_equal(all_y[global_rows],row["observed_labels"])
            relevant=np.r_[local[kept],local[~kept],np.setdiff1d(np.arange(len(eligible)),local)]
            order=np.argsort(relevant)
            npc=O(l_set_clean=local[kept],l_set_noisy=local[~kept],budget_size=100,cfg=cfg,lnl_obj=lnl,
                  u_set=np.setdiff1d(np.arange(len(eligible)),local),relevant_indices=relevant,
                  full_graph=pd.DataFrame(dict(x=order[x],y=order[y])),
                  delta_scheduler=O(current_delta=.65,update_delta=lambda *a,**k:.65))
            npc._divide_budget=lambda:ns["_divide_budget"](npc)
            anchors=global_rows[kept]
            prob=rank_probabilities(len(anchors))
            risk=[]
            for start in range(0,len(eligible),512):
                sim=z[eligible[start:start+512]]@z[anchors].T
                dist2=np.maximum(0.,2-2*sim)
                ranking=np.argsort(-np.exp(-dist2),axis=1,kind="stable")
                label=all_y[anchors[ranking]]
                risk.extend((label[:,1:]!=label[:,:1])@prob)
            risk=np.asarray(risk)[relevant]
            before=None
            for mode in ("npc","risk_only","additive"):
                alg,keys,pos,has,cached=row["state"]
                np.random.set_state((alg,np.asarray(keys,dtype=np.uint32),pos,has,cached))
                fn=(ns["select_samples"] if mode=="npc" else patched(text,ns,lambda self:risk+(mode=="additive")))
                with redirect_stdout(io.StringIO()):
                    new=eligible[fn(npc)[0]]
                ids_y=np.r_[global_rows,new]
                pred=all_y[ids_y[(t@z[ids_y].T).argmax(axis=1)]]
                acc=100*np.mean(pred==truth)
                if mode=="npc":
                    # Refuse pairs whenever a CPU graph/replay differs.
                    if not np.array_equal(new,row["next"]):
                        print(f'Skipping {cond} {row["budget"]}: native row ordering differs')
                        break
                    if abs(acc-row["reference_accuracy"])>.021:
                        raise ValueError("Unmatched reference 1NN")
                    before=new
                writer.writerow((cond,row["budget"],mode,acc,len(np.intersect1d(before,new))))
            print(cond,row["budget"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("npc","graph","bank","archive","human","snapshots","output"):p.add_argument(name,type=Path)
    run(p.parse_args())
