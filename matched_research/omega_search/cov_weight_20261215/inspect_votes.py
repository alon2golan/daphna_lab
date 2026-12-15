"""Post-selection checks. Never used as features for the selector."""
import sys
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import closer
from pilot import HERE,validated,CACHE,digest,R85,unit,weight


def check(bank):
    x,near,graph,eligible,labels,_,_=validated(bank)
    x=unit(x)
    if bank=='imagenet50':
        path=CACHE/'radius_screen_20261212/imagenet50/pc_r085/graph.npz'
        assert digest(path)==R85
        graph=load_npz(path).astype(bool).tocsr()
    graph.sort_indices()
    sims=closer.distances(bank,graph,x)
    rows=[]
    for c in ['cifar100n','sym20','sym40','asym30','asym50','clean']:
        if c not in labels:continue
        y=labels[c]
        for name in ('unit','pc_every_decay','pc_every_vote','pc_reopen_direct',
                     'pc_closer_every_decay','pc_closer_every_vote','pc_closer_reopen_direct'):
            path=HERE/bank/'orders'/c/f'{name}.npz'
            if not path.is_file():continue
            with np.load(path) as p:
                ids=p['local']
                np.testing.assert_array_equal(p['known'],y[ids])
                np.testing.assert_array_equal(p['rows'],eligible[ids])
            score=x@x[ids[:1400]].T
            current=np.zeros(len(x),int)
            best=np.full(len(x),-np.inf)
            threshold=best.copy()
            for b in range(100,1401,100):
                old=ids[:b-100]
                now=ids[b-100:b]
                w=weight(name.replace('pc_closer_', 'pc_'),x,near,graph,np.isfinite(threshold),current,old,y[old])
                if name=='unit':
                    w[np.isfinite(threshold)]=0
                w[old]=0
                improvement=np.full(len(x),-np.inf)
                closer.update(graph,sims,improvement,now)
                reached=improvement>threshold
                billed=reached if name.startswith('pc_closer_') else np.isfinite(improvement)
                cost=int(w[billed].sum())
                missed=int(w[billed & ~reached].sum())
                threshold=np.maximum(improvement,threshold)
                current_scores=score[:,b-100:b]
                k=current_scores.argmax(1)
                value=current_scores[np.arange(len(x)),k]
                current=np.where(value>best,k+b-100,current)
                best=np.maximum(best,value)
                selected=ids[:b]
                # Below this point only the diagnostics see true training labels.
                hidden=labels['clean'][selected]
                selected_corrupt=hidden!=y[selected]
                z=np.bincount(hidden)
                rows.append(dict(bank=bank,condition=c,method=name,budget=b,
                    vote_miss_pct=100*missed/cost if cost else np.nan,
                    covered_pct=np.isfinite(threshold).mean()*100,
                    corrupted_pct=100*selected_corrupt.mean(),corrupt_owner_pct=100*selected_corrupt[current].mean(),
                    true_classes=(z>0).sum(),effective_classes=b*b/(z@z)))
            print(bank,c,name,flush=True)
    pd.DataFrame(rows).to_csv(HERE/f'vote_check_{bank}.csv',index=False,float_format='%.6f')


if __name__=='__main__':check(sys.argv[1])
