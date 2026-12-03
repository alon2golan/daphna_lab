"""Evaluate the prescreened posterior-variance arm and its count-only ablation at native scale."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run as study
from weights import posterior_weights

ORIGINAL=study.ROOT
ROOT=HERE
METHODS=('posterior_variance','count_variance')
study.ROOT=ROOT
study.ACQUIRE=ROOT/'acquisitions'
study.heads.HEADS=ROOT
study.heads.ACQUIRE=study.ACQUIRE
study.heads.METHODS=METHODS
study.collect_heads.HEADS,study.collect_heads.ACQUISITIONS=ROOT, study.ACQUIRE/'runs'


def prepare():
    study.heads.prepare()
    dest=ROOT/'clusters.npz'
    if not dest.exists():
        dest.symlink_to(ORIGINAL/'clusters.npz')


def audited_one_nn():
    plan=study.worker.checked_plan(ROOT)
    eligible=np.load(ROOT/'inputs/eligible.npy')
    baseline=np.load(study.CACHE/'cache/first.npy')
    output=[]
    for method in METHODS:
        count_only_rows=None
        for condition in study.CONDITIONS:
            rows,_,records=study.heads.history(condition,method,plan,eligible)
            np.testing.assert_array_equal(rows[:100],eligible[baseline])
            if method=='count_variance':
                if count_only_rows is None:
                    count_only_rows=rows
                np.testing.assert_array_equal(rows,count_only_rows)
            output.extend(records)
    if len(output)!=400:
        raise ValueError('Incomplete 1NN audit')
    with (ROOT/'native_one_nn.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','acquire','fit','early','collect'])
    p.add_argument('task',nargs='?',type=int)
    a=p.parse_args()
    if a.action=='prepare':
        prepare()
    elif a.action=='collect':
        study.collect_heads.collect(ROOT/'native_accuracy.csv')
    elif a.action=='early':
        audited_one_nn()
    elif a.action=='fit':
        study.heads.run(study.CONDITIONS[a.task//2],METHODS[a.task%2])
    elif a.task==10:
        study.acquire('count_variance',weight_function=posterior_weights)
    else:
        condition=study.CONDITIONS[a.task]
        study.acquire('posterior_variance',conditions=(condition,),weight_function=posterior_weights,observed_condition=condition)
