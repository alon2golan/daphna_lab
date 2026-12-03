"""One-line discount correction for the matched native repeat-coverage ablation."""
import argparse
import csv
from pathlib import Path

import numpy as np

import experiment as baseline

METHOD='error_repeat_probcover'
ROOT=baseline.ROOT/'symmetric_inversion'
PARENT=baseline.ROOT
study=baseline.study
baseline.ROOT=ROOT
baseline.METHODS=(METHOD,)
study.ROOT=ROOT
study.ACQUIRE=ROOT/'acquisitions'
study.heads.HEADS=ROOT
study.heads.ACQUIRE=study.ACQUIRE
study.heads.METHODS=(METHOD,)


def prepare():
    ROOT.mkdir(exist_ok=True)
    study.heads.prepare()
    if not (ROOT/'gate.json').exists():
        (ROOT/'gate.json').symlink_to(PARENT/'gate.json')


def collect():
    plan=study.worker.checked_plan(ROOT)
    eligible=np.load(ROOT/'inputs/eligible.npy')
    output=[]
    for task in plan['tasks']:
        c=task['condition']
        _,_,records=study.heads.history(c,METHOD,plan,eligible)
        for row in records:
            b=int(row['budget'])
            path=ROOT/'trajectories'/task['id']/f'budget_{b:04d}/metrics.json'
            if not path.is_file():
                continue
            m=study.worker.source.read(path)
            if ((m['full_test_count'], m['membership_key'], m['annotation_budget'], m['method'],m['condition'])
                    != (10000,row['membership_key'],b,METHOD,c) or abs(m['accuracy_1nn_percent']-float(row['one_nn']))>.021):
                raise ValueError(f'Missing corrected pairing at {c}/{b}')
            output.append(dict(condition=c,method=METHOD,budget=b,seed=0,mlp=m['classifier_accuracy_percent'],
                               one_nn=m['accuracy_1nn_percent'],membership_key=row['membership_key'],annotation_sha256=row['annotation_sha256']))
    if output:
        tmp=ROOT/'accuracy.tmp'
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=output[0],lineterminator='\n')
            w.writeheader()
            w.writerows(output)
        tmp.replace(ROOT/'accuracy.csv')
    print(len(output),'verified neural budgets')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','acquire','fit','early','collect'))
    p.add_argument('task',nargs='?',type=int)
    a=p.parse_args()
    if a.mode=='prepare':
        prepare()
    elif a.mode=='acquire':
        baseline.acquire(a.task,corrected=True)
    elif a.mode=='fit':
        study.heads.run(baseline.CONDITIONS[a.task],METHOD)
    elif a.mode=='early':
        baseline.early()
    else:
        collect()
