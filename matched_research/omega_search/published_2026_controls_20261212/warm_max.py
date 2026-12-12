"""Supplementary common-start contrast for the published DAEM warm start."""
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
import torch

from fresh import CASES, DATA, OUT, checked_inputs, config, initial, native, native_score, nearest, write_rows
from selector import gaussian_batch, positive_edges


def coverage(kernel, ids):
    covered=np.zeros(len(kernel),dtype=np.float64)
    for lo in range(0,len(ids),20):
        covered=np.maximum(covered,kernel[ids[lo:lo+20]].max(axis=0))
    return covered


def complete(edges,covered,start):
    chosen=list(start)
    chosen.extend(gaussian_batch(edges,covered,chosen,np.ones(len(covered)),1400-len(chosen)))
    return np.asarray(chosen,dtype=int)


def main():
    rows,cases=checked_inputs()
    kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    stock=np.load(DATA/"orders/maxherding.npy")
    saved=OUT/"common500_max.npz"
    random,_,_=initial(rows,len(np.load(DATA/"train_targets.npy")))
    if saved.exists():
        with np.load(saved) as h:
            order=h["local"]
            np.testing.assert_array_equal(h["rows"],rows[order])
    else:
        archive_edges=sparse.load_npz(DATA/"unit_positive_edges.npz").tocsr()
        replay=complete(archive_edges,coverage(kernel,stock[:500]),stock[:500])
        np.testing.assert_array_equal(replay,stock)
        del archive_edges
        covered=coverage(kernel,random[:500])
        graph=positive_edges(kernel,covered)
        order=complete(graph,covered,random[:500])
        with saved.open("wb") as f:
            np.savez_compressed(f,local=order,rows=rows[order],replayed_stock_choices=900)
    np.testing.assert_array_equal(order[:500],random[:500])
    assert len(np.unique(order))==1400
    print("Recovered all 900 stock Gaussian choices from its usual first 500; computed matched random-first-500 continuation.",flush=True)
    x,test,val,global_y,truth=(np.load(DATA/(s+".npy")) for s in ("eligible","test","validation","train_targets","test_targets"))
    z,zt=nearest.norm(x),nearest.norm(test)
    validation_y=global_y[np.load(DATA/"validation_rows.npy")]
    cfg=config();torch.set_num_threads(1)
    output=OUT/"common500_max_scores.csv"
    import csv
    if output.exists():
        with output.open() as f: data=list(csv.DictReader(f))
    else:
        data=[]
    done={(r["condition"],int(r["budget"]),r["metric"]) for r in data}
    for case in CASES:
        draw,digest,obs=cases[case]
        best=np.full(len(truth),-np.inf);near=np.zeros(len(truth),dtype=int)
        for b in range(100,1401,100):
            ids=order[:b];block=ids[-100:];distance=z[block]@zt.T
            arg=distance.argmax(0);v=distance[arg,np.arange(len(truth))];use=v>best
            best[use]=v[use];near[use]=block[arg[use]]
            if b<600:continue
            for metric in (("one_nn","mlp") if b in (800,1400) else ("one_nn",)):
                if (case,b,metric) in done:continue
                score=(100*np.mean(obs[near]==truth) if metric=="one_nn"
                       else native_score(ids,obs[ids],x,val,validation_y,test,truth,cfg))
                data.append(dict(bank="fresh_simclr",condition=case,seed=0,draw=draw,budget=b,metric=metric,
                    method="random500_maxherding",annotation_sha256=digest,membership_key=native.study.membership_key(rows[ids],obs[ids]),
                    test_count=len(truth),accuracy=score))
                write_rows(output,data)
        print("Scored common-start Max on",case,flush=True)


if __name__=="__main__":
    main()
