"""Check selected IDs, real annotations and paired measurements including the ablation."""
import ast
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from bank import HERE, ARCHIVE, validated, histories, membership, metadata, digest, SHARED
from run_native import METHODS
sys.path.insert(0,str(HERE.parent))
from paired_acquisition_scores import KEY, compare, summarize, write

CHECK = [100,400,800,1400]


def nearest():
    scope = dict(np=np,BUDGETS=tuple(range(100,1401,100)))
    for path, name in [(HERE.parent/'local_ball_20261211/curve_readout.py','unit'),
                       (HERE.parent/'consensus_target_20261211/exploratory_nn.py','neighbors')]:
        fn = next(node for node in ast.parse(path.read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name==name)
        exec(compile(ast.Module(body=[fn], type_ignores=[]),str(path),'exec'),scope)
    return scope['neighbors']


def score(bank):
    train, _, _, eligible, targets, test, truth = validated(bank)
    nn = nearest()
    source = histories(bank,eligible)['probcover']
    out = HERE/bank
    info = json.loads((out/'order_audit.json').read_text())
    meta = metadata(bank)
    assert meta['eligible_sha256']==info['eligible_sha256']
    result=[]
    overlap=[]
    for arm in ('unit',*METHODS):
        with np.load(out/'orders'/(arm+'.npz'),allow_pickle=False) as z:
            ids = z['local']
            rows = z['rows']
            np.testing.assert_array_equal(rows,eligible[ids])
        receipt=info['arms'][arm]
        assert receipt['order_sha256']==hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()
        assert len(ids)==len(np.unique(ids))==receipt['unit_replay']==1400 and min(ids)>=0
        np.testing.assert_array_equal(ids[:100],source[:100])
        if arm=='unit':
            np.testing.assert_array_equal(ids,source)
        predictions=nn(train,test,ids)
        for i,b in enumerate(range(100,1401,100)):
            changed=len(set(ids[:b])-set(source[:b]))
            assert changed==receipt['trace'][i]['different']
            assert np.isin(predictions[i],ids[:b]).all()
            overlap.append(dict(bank=bank, method=arm, budget=b, different=changed,
                                covered=receipt['trace'][i]['covered'], moved=receipt['trace'][i]['moved'],
                                clean_classes=len(np.unique(targets['clean'][ids[:b]]))))
            for c,y in targets.items():
                result.append(dict(bank=bank,method=arm,condition=c,budget=b,seed=0,
                    annotation_sha256=meta['annotations'][c][1], membership_key=membership(rows[:b],y[ids[:b]]),
                    test_count=len(test),one_nn=100*np.mean(y[predictions[i]]==truth)))
    return pd.DataFrame(result),pd.DataFrame(overlap)


def collect():
    controls = pd.read_csv(ARCHIVE/'accuracy.csv')
    shared = pd.read_csv(SHARED/'accuracy.csv').query("method=='shared_pc'")
    results=[]; changes=[]
    for bank in ('simclr','byol','imagenet50'):
        if not (HERE/bank/'orders/any_peer_pc.npz').is_file():
            continue
        out=HERE/bank
        if '--replay' in sys.argv or not (out/'local_nn.csv').is_file():
            frame,overlap=score(bank)
            write(frame,out/'local_nn.csv')
            write(overlap,out/'overlap.csv')
        frame=pd.read_csv(out/'local_nn.csv')
        changes.append(pd.read_csv(out/'overlap.csv'))
        reference=controls.query("bank==@bank and method=='probcover'")
        keys=KEY+['membership_key']
        replay=frame.query("method=='unit'").merge(reference,on=keys,validate='one_to_one')
        assert len(replay)==len(reference)==len(frame)//3
        np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,rtol=0,atol=1e-5)
        rows=frame.query("method!='unit'").copy()
        keys=keys+['test_count','method']
        if (out/'candidate_nn.csv').is_file():
            original=pd.read_csv(out/'candidate_nn.csv')
            match=rows.merge(original,on=keys,validate='one_to_one')
            assert len(match)==len(rows)==len(original)
            np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,rtol=0,atol=1e-5)
        fits=sorted((out/'native').glob('*.csv'))
        if fits:
            native=pd.concat([pd.read_csv(p) for p in fits],ignore_index=True)
            assert native.mlp.between(0,100).all()
            rows=rows.merge(native[keys+['mlp']],on=keys,how='left',validate='one_to_one')
            assert rows.mlp.count()==len(native)
        else:
            rows['mlp']=np.nan
        results.append(rows)
    data=pd.concat(results,ignore_index=True)
    both=pd.concat([data,shared],ignore_index=True)
    pairs=compare(both,controls,METHODS,{'delegate_pc':['any_peer_pc','shared_pc'],'any_peer_pc':['shared_pc']})
    summary=summarize(pairs)
    mlp=pairs.query("candidate=='delegate_pc' and metric=='mlp' and budget in @CHECK")
    index=['bank','condition']
    a=mlp[mlp.reference=='best_three'].groupby(index).delta_pp.agg(cells='size',wins=lambda x:(x>0).sum(),mean_pp='mean')
    a['ablation_pp']=mlp[mlp.reference=='any_peer_pc'].groupby(index).delta_pp.mean()
    a['passes_screen']=(a.cells==4)&(a.wins>=3)&(a.mean_pp>=.5)&(a.ablation_pp>0)
    for name,frame in [('accuracy',data),('summary',summary),('paired',pairs),('conditions',a.reset_index()),('overlap',pd.concat(changes))]:
        write(frame,HERE/(name+'.csv'))
    print(summary.query("regime=='clean' and reference=='best_three'").round(3).to_string(index=False))
    print('MLP fits',data.mlp.count(),'of 232, passed',a[a.passes_screen].index.tolist())


if __name__=='__main__':
    collect()
