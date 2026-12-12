"""Paired, class-stratified test-image intervals, conditional on the actual clean acquisitions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from score import ev, HERE, PREVIOUS

sys.path.insert(0,str(PREVIOUS))
import bootstrap as original

def rows(file,bank,method):
    with file.open() as f:
        return {int(r['budget']):r for r in csv.DictReader(f) if r['bank']==bank and r['method']==method and r['condition']=='clean'}

def predictions(bank, method, budget, row, source):
    original.ROOT=source
    pred=original.find_native(bank,'clean',method,budget,row['membership_key'])
    if pred is not None:return pred
    # The archive's independent study may have saved a membership-keyed image prediction.
    if bank=='imagenet50':
        for p in [HERE.parent/'imagenet50_covsplit_20261208',PREVIOUS/bank/'evaluation',HERE/bank/'evaluation']:
            path=p/'scores'/(row['membership_key']+'.predictions.npy')
            if path.exists():return np.load(path)
        proof=HERE/bank/('clean_parent_replay_'+method+'.json')
        if proof.exists():
            item=json.loads(proof.read_text())[str(budget)]
            if item['exact']:
                assert item['membership']==row['membership_key']
                path=HERE/'parent_replay'/bank/'evaluation/scores'/(row['membership_key']+'.predictions.npy')
                assert ev.t.sha(path)==item['prediction_sha256']
                return np.load(path)
    return None

def main(bank,parent):
    truth=ev.t.archive(bank)[-1]
    core=rows(PREVIOUS/'archive_native.csv',bank,parent)
    methods={parent:(core,PREVIOUS)}
    for prefix in ['single','multi']:
        arm=prefix+'_'+parent
        methods[arm]=(rows(HERE/bank/'native'/('clean_'+arm+'.csv'),bank,arm),HERE)
    fit={}
    for m,(records,source) in methods.items():
        for b,row in records.items():
            if not 100<=b<=1400:continue
            preds=predictions(bank,m,b,row,source)
            if preds is not None:
                assert preds.shape==truth.shape
                np.testing.assert_allclose(100*np.mean(preds==truth),float(row['mlp']),atol=1e-5,rtol=0)
                fit[m,b]=preds
    out=[]
    for candidate,reference in [('multi_'+parent,parent),('single_'+parent,parent),('multi_'+parent,'single_'+parent)]:
        for scope,budgets in [('screen',(100,400,800,1400)),('full',tuple(range(100,1401,100)))]:
            available=[b for b in budgets if (candidate,b) in fit and (reference,b) in fit]
            record=dict(bank=bank,arm=candidate,reference=reference,scope=scope,available=len(available),
                        required=len(budgets),test_count=len(truth),mean_pp='',lo95_pp='',hi95_pp='')
            if len(available)==len(budgets):
                vals=original.paired_interval(np.stack([fit[candidate,b] for b in budgets]),
                                              np.stack([fit[reference,b] for b in budgets]),truth)
                record.update(zip(('mean_pp','lo95_pp','hi95_pp'),vals))
            out.append(record)
    ev.write_csv(HERE/bank/('clean_intervals_'+parent+'.csv'),out)
    print(bank,parent,[(r['arm'],r['reference'],r['scope'],r['available']) for r in out],flush=True)

if __name__=='__main__':main(sys.argv[1],sys.argv[2])
