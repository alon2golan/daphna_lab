"""Paired original and empirical reference panels with explicit baseline checks."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from cover import METHODS,check

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from paired_acquisition_scores import KEY,compare,summarize,write

CAND=(*METHODS,'released_chance')
JOIN=KEY+['method','test_count','membership_key']
BUDGETS=list(range(100,1401,100))
CHECK=(100,400,800,1400)


def parent(name):
    return 'probcover' if name in METHODS else 'released_uherding'


def validate(df,controls):
    assert not df.duplicated(KEY+['method']).any()
    assert df.seed.eq(0).all() and df.one_nn.between(0,100).all()
    assert df.test_count.eq(np.where(df.bank.eq('imagenet50'),2500,10000)).all()
    assert set(df.method)<={*CAND,'paired_margin'}
    first=df[df.budget.eq(100)].copy()
    first['method']=first.method.map(parent)
    paired=first.merge(controls,on=KEY+['method','membership_key'],validate='many_to_one')
    assert len(paired)==len(first)
    for metric in ('mlp','one_nn'):
        ok=paired[metric+'_x'].notna()
        np.testing.assert_allclose(paired.loc[ok,metric+'_x'],paired.loc[ok,metric+'_y'],atol=1e-5,rtol=0)
    for (bank,c,arm),s in df.groupby(['bank','condition','method']):
        assert sorted(s.budget)==BUDGETS
        bankdir=ROOT/bank
        if arm in METHODS:
            seen=set()
            for r in s.sort_values('budget').iloc[1:].itertuples():
                info=json.loads((bankdir/f'rounds/{c}/{arm}/{r.budget-100:04d}.json').read_text())
                assert (info['method'],info['bank'],info['condition'],info['budget'])==(arm,bank,c,r.budget)
                assert info['annotation_sha256']==r.annotation_sha256 and info['membership_key']==r.membership_key
                chosen=set(info['selected_global'])
                assert len(chosen)==100 and not chosen.intersection(seen)
                seen.update(chosen)
                assert 0<=info['common_selections']<=100 and info['prior_fallbacks']==0
        else:
            assert bank=='imagenet50'
            cert=json.loads((bankdir/'certified.json').read_text())
            assert cert['cold_matches_archive'] and cert['unchanged_and_interposed_200_identical']
            record=json.loads((bankdir/f'certificates/{c}_{arm}.json').read_text())
            assert record['annotation_sha256']==s.annotation_sha256.iloc[0] and len(record['rounds'])==14
            for r in record['rounds'][1:]:
                same=r['native_margin_sha256']==r['effective_weight_sha256']
                assert same==(arm=='paired_margin')
    print('Verified starts, selection histories, annotations, and classifier fit keys')


def evaluate():
    check()
    files=sorted(ROOT.glob('*/nearest/*.csv'))
    if not files:
        print('Waiting for a complete history')
        return
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    files=sorted(ROOT.glob('*/native/*.csv'))
    if files:
        fits=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
        df=df.merge(fits[JOIN+['mlp']],how='left',on=JOIN,validate='one_to_one')
        assert len(fits)==df.mlp.count() and fits.mlp.between(0,100).all()
    else:df['mlp']=np.nan
    controls=pd.read_csv(ROOT.parent/'graph_variance_weight_20261211/accuracy.csv')
    validate(df,controls)
    write(df,ROOT/'accuracy.csv')
    shared=pd.read_csv(ROOT.parent/'shared_replacements_20261212/original/accuracy.csv').query("method=='shared_pc'")
    tuned=pd.read_csv(ROOT.parent/'radius_winners_20261212/plain_mlp.csv').assign(method='pc_tuned')
    full=pd.read_csv(ROOT.parent/'chance_margin_20261212/accuracy.csv').query("method=='chance_margin'")
    add=[x[KEY+['method','mlp','one_nn']] for x in (shared,tuned,full)]
    panel=pd.concat([df,*add],ignore_index=True)
    links={'chance_pc':['margin_pc','shared_pc'],'joint_pc':['margin_pc','shared_pc','chance_pc'],
           'released_chance':['paired_margin','chance_margin'],'margin_pc':[]}
    pairs=compare(panel,controls,CAND,{m:[*r,'pc_tuned'] for m,r in links.items()})
    print('1NN and MLP',len(df),df.mlp.count())
    if pairs.empty:return
    group=KEY+['metric','candidate']
    extra=[]
    for label,refs in [('best_four',['best_three','pc_calibrated']),('best_nine',['best_eight','pc_tuned'])]:
        sub=pairs.loc[pairs.reference.isin(refs)]
        sub=sub[sub.groupby(group).reference.transform('nunique').eq(len(refs))]
        if not sub.empty:extra.append(sub.loc[sub.groupby(group).reference_accuracy.idxmax()].assign(reference=label))
    pairs=pd.concat([pairs,*extra],ignore_index=True)
    assert not pairs.duplicated(group+['reference']).any()
    write(pairs,ROOT/'paired.csv')
    write(summarize(pairs),ROOT/'summary.csv')
    short=pairs[(pairs.metric=='mlp')&pairs.budget.isin(CHECK)]
    agg=short.groupby(['bank','condition','candidate','reference']).delta_pp.agg(cells='size',
               wins=lambda s:s.gt(0).sum(),ties=lambda s:s.eq(0).sum(),mean_pp='mean').reset_index()
    write(agg,ROOT/'screen.csv')
    gates=[]
    for (b,c,arm),g in agg.groupby(['bank','condition','candidate']):
        d=g.set_index('reference')
        base='paired_margin' if arm=='released_chance' else 'probcover'
        main=d.loc['best_three']
        complete=main.cells==4 and base in d.index and d.loc[base,'cells']==4
        direct=d.loc[base,'mean_pp'] if complete else np.nan
        passed=complete and main.wins>=3 and main.mean_pp>=.50 and direct>0.
        gates.append(dict(bank=b,condition=c,method=arm,cells=int(main.cells),wins=int(main.wins),
            vs_core=main.mean_pp,vs_parent=direct,vs_eight=d.loc['best_eight','mean_pp'],
            gate=('pass' if passed else 'fail') if complete else 'pending'))
    if gates:
        gate=pd.DataFrame(gates)
        write(gate,ROOT/'gate.csv')
        print(gate.round(3).to_string(index=False))


if __name__=='__main__':evaluate()
