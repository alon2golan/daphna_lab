"""Retrospective accuracy decomposition. Never used by a selector or by a classifier."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from pilot import HERE, ABL, validated, unit, metadata, local, membership
from unseen import annotated, digest_array

LEAD='pc_closer_every_vote'
METHODS=('probcover','maxherding',LEAD)
DRAWS=tuple(range(2026121511,2026121516))
RATES=[x+str(r) for x in ('sym','asym') for r in (20,30,40,50)]


def components(link, test_y, clean, observed):
    true_hit=clean[link]==test_y
    actual_hit=observed[link]==test_y
    harm=np.count_nonzero(true_hit & ~actual_hit)
    rescue=np.count_nonzero(~true_hit & actual_hit)
    assert true_hit.sum()-harm+rescue==actual_hit.sum()
    return dict(semantic=100*true_hit.mean(),harm=100*harm/len(link),rescue=100*rescue/len(link),
                exposure=100*np.mean(clean[link]!=observed[link]),accuracy=100*actual_hit.mean())


def run(bank):
    raw,_,_,eligible,observations,features,test_y=validated(bank)
    x,test=unit(raw),unit(features)
    meta=metadata(bank)
    clean=np.load(local(meta['annotations']['clean'][0]))
    np.testing.assert_array_equal(clean[eligible],observations['clean'])
    for c in RATES:
        np.testing.assert_array_equal(annotated(bank,clean,c,0)[eligible],observations[c])
    ids={m:np.load(ABL/'long_grid/orders'/bank/(m+'.npz'))['ids'][:2000] for m in METHODS[:2]}
    old=pd.read_csv(HERE/'locked_scores.csv',dtype={'draw':str})
    old=old[old.bank.eq(bank) & old.method.isin(METHODS)].set_index(['condition','draw','method','budget'])
    assert old.index.is_unique
    rows=[]
    cached={}
    with np.load(HERE/'selected_indices.npz') as archive:
        for c in RATES+(['cifar100n'] if bank!='imagenet50' else []):
            for draw in (['fixed'] if c=='cifar100n' else map(str,DRAWS)):
                if draw=='fixed':
                    y=observations[c]
                    h=meta['annotations'][c][1]
                else:
                    yfull=annotated(bank,clean,c,int(draw))
                    h=digest_array(yfull)
                    y=yfull[eligible]
                ids[LEAD]=archive[f'locked/{bank}/{draw}_{c}/selected']
                for m in METHODS:
                    order=ids[m]
                    assert len(order)==len(np.unique(order))==2000
                    if m not in cached or m==LEAD:
                        sim=test@x[order].T
                        cached[m]={b:order[sim[:,:b].argmax(1)] for b in range(100,2001,100)}
                    for budget,idx in cached[m].items():
                        q=order[:budget]
                        key=membership(eligible[q],y[q])
                        row=old.loc[(c,draw,m,budget)]
                        assert row.membership_key==key and row.annotation_sha256==h
                        stats=components(idx,test_y,observations['clean'],y)
                        assert abs(stats['accuracy']-row.one_nn)<1e-5
                        rows.append(dict(bank=bank,condition=c,draw=draw,method=m,budget=budget,
                            labeled_noise=100*np.mean(y[q]!=observations['clean'][q]),
                            true_classes=len(np.unique(observations['clean'][q])),**stats))
            print(bank,c,len(rows),flush=True)
    assert len(rows)==len(old)
    pd.DataFrame(rows).to_csv(HERE/f'mechanism_{bank}.csv',index=False,float_format='%.7f')


def report():
    data=pd.concat([pd.read_csv(HERE/f'mechanism_{bank}.csv',dtype={'draw':str}) for bank in ('byol','simclr','imagenet50')])
    keys=['bank','condition','draw','budget']
    assert len(data)==3*20*(3*8*5+2) and not data.duplicated(keys+['method']).any()
    assert data.groupby(keys).method.nunique().eq(3).all()
    # The operator is linear, so averages preserve this identity as well.
    assert (data.semantic-data.harm+data.rescue-data.accuracy).abs().max()<1e-5
    for prefix in ('sym','asym','cifar100n'):
        part=data[data.condition.str.startswith(prefix)&data.budget.le(1400)]
        print(prefix,part.groupby('method')[['labeled_noise','exposure','semantic','harm','rescue','accuracy']].mean().round(2).to_string())
    out=data.groupby(['bank','condition','method','budget']).agg(
        draws=('draw','nunique'),**{k:(k,'mean') for k in ('labeled_noise','exposure','semantic','harm','rescue','accuracy','true_classes')}).reset_index()
    assert out.draws.eq(np.where(out.condition.eq('cifar100n'),1,5)).all()
    out.to_csv(HERE/'mechanism.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:run(sys.argv[1])
