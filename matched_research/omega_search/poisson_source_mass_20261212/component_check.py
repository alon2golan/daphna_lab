"""Prove unreachable release stopping rules without running a classifier."""
import json
from scipy.sparse import csgraph
import numpy as np
import torch
from model import geometry
from study import ROOT, frozen, BUDGETS


def main(bank):
    torch.set_num_threads(4)
    raw,test,_,_,order,labels=frozen(bank,'maxherding')
    # A single held-out feature suffices for constructing the unused extension object.
    w,_,_=geometry(raw,test[:1],'cpu')
    _,components=csgraph.connected_components(w,directed=False)
    degree=np.asarray(w.sum(1)).ravel();stationary=degree/degree.sum();sizes=np.bincount(components)
    records=[]
    for budget in BUDGETS:
        occupied=np.unique(components[order[:budget]])
        absent=~np.isin(components,occupied)
        largest=float(stationary[absent].max()) if absent.any() else 0.
        records.append(dict(budget=budget,component_labeled_counts=np.bincount(components[order[:budget]],minlength=len(sizes)).tolist(),largest_unreachable=largest,tolerance=1/len(components),
                           all_noise_conditions_unreachable=bool(largest>1/len(components))))
    target=ROOT/bank/'component_preflight.json';target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(dict(bank=bank,component_sizes=sizes.tolist(),labels=len(labels),records=records),indent=2)+'\n')
    print(bank,sizes.tolist(),sum(r['all_noise_conditions_unreachable'] for r in records),'provably unavailable budgets',flush=True)


if __name__=='__main__':
    import sys
    main(sys.argv[1])
