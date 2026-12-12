"""Separate image-paired intervals against a fresh native fit on the identical original labels."""
import json
import numpy as np
from clean_ci import HERE, ev, original, predictions, rows


def main():
    bank='imagenet50'
    folder=HERE/bank
    proof=json.loads((folder/'clean_parent_replay_probcover.json').read_text())
    truth=ev.t.archive(bank)[-1]
    parent={}
    for b,p in proof.items():
        file=HERE/'parent_replay'/bank/'evaluation/scores'/(p['membership']+'.predictions.npy')
        assert ev.t.sha(file)==p['prediction_sha256']
        pred=np.load(file)
        np.testing.assert_allclose(100*np.mean(pred==truth),p['replay'],atol=1e-7,rtol=0)
        parent[int(b)]=pred
    result=[]
    for arm in ['multi_probcover','single_probcover']:
        scores=rows(folder/'native'/('clean_'+arm+'.csv'),bank,arm)
        pred={b:predictions(bank,arm,b,r,HERE) for b,r in scores.items()}
        assert len(pred)==14 and all(v is not None for v in pred.values())
        for scope,bs in [('all_14',sorted(parent)),('equal_archived_scalars',[b for b in sorted(parent) if proof[str(b)]['exact']])]:
            mean,low,high=original.paired_interval(np.stack([pred[b] for b in bs]),np.stack([parent[b] for b in bs]),truth)
            result.append(dict(bank=bank,scope=scope,arm=arm,budgets=len(bs),mean_pp=mean,lo95_pp=low,hi95_pp=high))
    ev.write_csv(folder/'clean_refit_intervals_probcover.csv',result)


if __name__=='__main__':main()
