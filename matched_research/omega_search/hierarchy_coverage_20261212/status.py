"""Prove matched native/1NN memberships and completeness, also usable during collection."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ARMS={s+'_'+p for s in ['multi','single'] for p in ['maxherding','probcover']}
FOUR={100,400,800,1400}
ALL=set(range(100,1401,100))
CASES=['clean',*[f'{kind}{r}' for kind in ['sym','asym'] for r in [20,30,40,50]]]


def read(files):
    result={}
    for f in files:
        with f.open() as stream:
            for r in csv.DictReader(stream):
                if r['method'] not in ARMS:continue
                key=r['method'],r['condition'],int(r['budget'])
                assert key not in result,key
                result[key]=r
    return result


def check():
    total=True
    for bank in ['simclr','imagenet50','local_cifar']:
        p=HERE/bank;local=bank=='local_cifar'
        nn=read(p.glob('*_nearest.csv') if local else p.glob('candidate_nn_*.csv'))
        fits=read(p.glob('*_native.csv') if local else (p/'native').glob('*.csv'))
        cases=CASES+([] if bank=='imagenet50' else ['cifar100n'])
        required={(m,c,b) for m in ARMS for c in cases for b in (ALL if c=='clean' and not local else FOUR)}
        required_nn={(m,c,b) for m in ARMS for c in cases for b in ALL}
        assert set(fits)<=required and set(nn)<=required_nn
        for key in set(fits)&set(nn):
            for field in ['seed','annotation_sha256','membership_key','test_count']:
                assert fits[key][field]==nn[key][field], (bank,key,field)
        for kind in ['maxherding','probcover']:
            if bank=='imagenet50':continue
            for case in cases:
                for table,metric in [(fits,'accuracy' if local else 'mlp'),(nn,'accuracy' if local else 'one_nn')]:
                    keys=[(s+'_'+kind,case,100) for s in ['multi','single']]
                    if all(k in table for k in keys):
                        a,b=(table[k] for k in keys)
                        assert a['membership_key']==b['membership_key']
                        np.testing.assert_allclose(float(a[metric]),float(b[metric]),atol=1e-6,rtol=0)
        receipts=all((p/(kind+'_audit.json')).is_file() and 'overlap_multi_single' in json.loads((p/(kind+'_audit.json')).read_text()) for kind in ['maxherding','probcover'])
        ci=0 if local else len(list(p.glob('clean_intervals_*.csv')))
        complete=(set(fits)==required and set(nn)==required_nn and receipts and (local or ci==2))
        if not local and (HERE/'logs/ties.id').exists():
            complete &= (p/'plain_gain_path.csv').exists()
        if bank=='imagenet50' and (HERE/'logs/parent-replay-imagenet50-probcover.id').exists():
            proof=p/'clean_parent_replay_probcover.json'
            if proof.exists():
                nreplayed=sum(r['exact'] for r in json.loads(proof.read_text()).values())
                with (p/'clean_intervals_probcover.csv').open() as f:
                    paired=[int(r['available']) for r in csv.DictReader(f) if r['scope']=='full' and r['reference']=='probcover']
                complete &= len(paired)==2 and min(paired)>=nreplayed
            else:
                complete=False
        total&=complete
        print(f'{bank}: {len(fits)}/{len(required)} native, {len(nn)}/{len(required_nn)} 1NN, clean interval files {ci}.',flush=True)
    return total


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');args=p.parse_args()
    complete=check();sys.exit(75 if args.require_complete and not complete else 0)
