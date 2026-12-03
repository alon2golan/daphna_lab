"""Post-small-pool ablation using the inverse of each cluster's original size."""
import argparse
import csv

import numpy as np

import run as shared

STUDY=shared.ROOT/'static_ablation'
ORIGINAL=shared.ROOT
METHOD='partition_static'
heads=shared.heads
shared.ROOT=STUDY
shared.ACQUIRE=STUDY/'acquisitions'
heads.HEADS=STUDY
heads.ACQUIRE=shared.ACQUIRE
heads.METHODS=(METHOD,)


def prepare():
    STUDY.mkdir(exist_ok=True)
    heads.prepare()
    dest=STUDY/'clusters.npz'
    if not dest.exists():
        dest.symlink_to(ORIGINAL/'clusters.npz')


def collect():
    plan=heads.worker.checked_plan(STUDY)
    eligible=np.load(STUDY/'inputs/eligible.npy')
    output=[]
    for task in plan['tasks']:
        condition=task['condition']
        folder=STUDY/'trajectories'/task['id']
        if not (folder/'trajectory.json').is_file():
            continue
        _,_,records=heads.history(condition, METHOD, plan, eligible)
        for r in records:
            b=int(r['budget'])
            s=heads.worker.source.read(folder/f'budget_{b:04d}/metrics.json')
            if (s['full_test_count'], s['membership_key'], s['annotation_budget'], s['condition'], s['method']) != (10000,r['membership_key'],b,condition,METHOD) or abs(s['accuracy_1nn_percent']-float(r['one_nn']))>.021:
                raise ValueError('Static readout differs from acquisition history')
            output.append(dict(condition=condition,method=METHOD,budget=b,seed=0,mlp=s['classifier_accuracy_percent'],one_nn=s['accuracy_1nn_percent'],
                               membership_key=s['membership_key'],annotation_sha256=r['annotation_sha256']))
    if len(output)!=200:
        raise ValueError('Incomplete static ablation')
    with (STUDY/'accuracy.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n');w.writeheader();w.writerows(output)
    print(len(output),'verified static checkpoints')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','acquire','collect',*map(str,range(10))])
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    elif action=='acquire':
        shared.acquire(METHOD)
    elif action=='collect':
        collect()
    else:
        heads.run(shared.CONDITIONS[int(action)], METHOD)
