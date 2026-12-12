"""On each actual occupancy history, distinguish reordering a raw PC tie from a strict override."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'graph_variance_weight_20261211'))
import order


def record(bank):
    data=order.load_source("covherding_balanced_coverage_20261211/geometry.py","pinned_radius",
        "d9956ac65417a784f8fd72c1ab57b4a5fe3670fc99bbe6d184737e1fa4e0fd57")
    _,_,_,ball_file,radius,_=data.source(bank)
    audit=json.loads((HERE/bank/'probcover_audit.json').read_text())
    assert order.sha(ball_file)==audit['source']['ball_sha256']
    outgoing=radius.tocsr();incoming=radius.tocsc();n=radius.shape[0]
    rows=[]
    for method in ['probcover','multi_probcover','single_probcover']:
        with np.load(HERE/bank/'orders'/(method+'.npz')) as saved:history=saved['local']
        degrees=np.diff(outgoing.indptr).copy()
        covered=np.zeros(n,bool)
        same=tiebreak=override=lost=0
        for step,pick in enumerate(history,1):
            raw=np.argmax(degrees);best=int(degrees[raw]);gain=int(degrees[pick])
            assert best>0 and gain>0
            if raw==pick:same+=1
            elif best==gain:tiebreak+=1
            else:override+=1
            lost+=best-gain
            if method=='probcover':assert raw==pick
            targets=outgoing.indices[outgoing.indptr[pick]:outgoing.indptr[pick+1]]
            new=targets[~covered[targets]]
            assert len(new)==gain
            for target in new:
                candidates=incoming.indices[incoming.indptr[target]:incoming.indptr[target+1]]
                degrees[candidates]-=1
            covered[new]=True
            if step%100==0:
                assert same+tiebreak+override==step
                rows.append(dict(bank=bank,method=method,budget=step,original_choice=same,alternative_raw_tie=tiebreak,
                    lower_raw_degree=override,mean_raw_degree_forgone=lost/step,raw_covered_fraction=covered.mean()))
    dest=HERE/bank/'plain_gain_path.csv';tmp=dest.with_suffix('.pending')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(dest)
    print(bank,'original 1400 stepwise argmax choices all match',flush=True)


if __name__=='__main__':
    for bank in ['simclr','imagenet50']:record(bank)
