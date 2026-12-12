"""Pair two acquisition weights against the radius chosen by the purity rule."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
sys.path.insert(0,str(LIB))
from paired_acquisition_scores import KEY, compare, summarize, write

CANDIDATES=['shared_cal','delegate_cal']


def collect():
    panels=[]
    refs=pd.read_csv(LIB/'graph_variance_weight_20261211/accuracy.csv')
    old=[pd.read_csv(LIB/'shared_replacements_20261212/original/accuracy.csv'),
         pd.read_csv(LIB/'selection_pilot_20261212/accuracy.csv')]
    keys=KEY+['membership_key','test_count','method']
    for bank in ['simclr','byol','imagenet50']:
        folder=HERE/bank
        if bank=='imagenet50':
            f=pd.concat(old)
            d=f.query("bank=='imagenet50' and method in ['delegate_pc','shared_pc']").copy()
            d['method']=d.method.str.replace('_pc','_cal')
            check=refs.query('bank==@bank and method in ["pc_calibrated","probcover"]')
            assert (check.groupby(KEY).membership_key.nunique()==1).all()
        elif (folder/'candidate_nn.csv').is_file():
            d=pd.read_csv(folder/'candidate_nn.csv')
            info=json.loads((folder/'order_audit.json').read_text())
            assert info['radius']==.50
            for method in ['unit',*CANDIDATES]:
                with np.load(folder/'orders'/(method+'.npz')) as inputs:
                    rows=inputs['rows']
                assert info['arms'][method]['unit_replay']==1400 and len(rows)==len(set(rows))==1400
                assert hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()==info['arms'][method]['order_sha256']
            native=sorted((folder/'native').glob('*.csv'))
            if native:
                fits=pd.concat([pd.read_csv(p) for p in native])
                d=d.merge(fits[keys+['mlp']],on=keys,how='left',validate='one_to_one')
                assert len(fits)==d.mlp.count()
            else:
                d['mlp']=np.nan
        else:
            continue
        assert d.bank.eq(bank).all() and set(d.method)==set(CANDIDATES)
        assert len(d)==(252 if bank=='imagenet50' else 280)
        same=refs.query('bank==@bank and method=="pc_calibrated" and budget==100')
        start=d.query('budget==100').merge(same,on=KEY+['membership_key'],validate='many_to_one')
        assert len(start)==2*len(same)
        np.testing.assert_allclose(start.one_nn_x,start.one_nn_y,atol=.00001)
        panels.append(d.assign(radius=.65 if bank=='imagenet50' else .50))
    scores=pd.concat(panels,ignore_index=True)
    pairs=compare(scores,refs,CANDIDATES,{})
    core=pairs[pairs.reference.isin(['best_three','pc_calibrated'])]
    groups=KEY+['metric','candidate']
    b=core.loc[core.groupby(groups).reference_accuracy.idxmax()].copy()
    b['reference']='best_four'
    pairs=pd.concat([pairs,b],ignore_index=True)
    write(scores,HERE/'accuracy.csv')
    write(pairs,HERE/'paired.csv')
    summary=summarize(pairs)
    write(summary,HERE/'summary.csv')
    print(summary.query("reference=='pc_calibrated' and regime=='clean'").round(2).to_string(index=False))


if __name__=='__main__':
    collect()
