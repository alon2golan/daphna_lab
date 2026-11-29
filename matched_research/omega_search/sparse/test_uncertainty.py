"""Class-stratified test-image uncertainty conditional on the three acquired human-label sets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BUDGETS = (400,800,1200,1600,2000)


def interval(image_differences, truth):
    # Retain the equal-class test design and treat all budgets for an image as paired.
    variance = 0.
    for cls in np.unique(truth):
        group = image_differences[truth == cls]
        variance += (len(group)/len(truth))**2 * group.var(ddof=1)/len(group)
    mean = 100*image_differences.mean()
    half = 1.96*100*np.sqrt(variance)
    return dict(delta_pp=round(mean,4), ci_low_pp=round(mean-half,4), ci_high_pp=round(mean+half,4))


def analyze(bank, human, histories, native, output, selection_output=None):
    hashes = json.loads((bank/'inputs.json').read_text())['bank_sha256']
    for key,value in hashes.items():
        if hashlib.sha256((bank/(key+'.npy')).read_bytes()).hexdigest()!=value:
            raise ValueError('Feature bank identity changed')
    np.testing.assert_array_equal(np.load(bank/'train_targets.npy'),np.load(human/'clean.npy'))
    manifest = json.loads((human/'manifest.json').read_text())
    if hashlib.sha256((human/'human.npy').read_bytes()).hexdigest()!=manifest['human_sha256']:
        raise ValueError('Human labels changed')
    observed = np.load(human/'human.npy')
    truth = np.load(bank/'test_targets.npy')
    test = np.load(bank/'test_features.npy')
    test /= np.linalg.norm(test,axis=1,keepdims=True)
    train = np.load(bank/'train_features.npy')
    train /= np.linalg.norm(train,axis=1,keepdims=True)
    eligible = np.load(histories/'eligible.npy')
    first = np.load(histories/'first.npy')
    with (histories/'acquisitions.csv').open() as stream:
        baseline = list(csv.DictReader(stream))
    ordered = {'maxherding':np.asarray([int(r['row_index']) for r in baseline])}
    np.testing.assert_array_equal(observed[ordered['maxherding']], [int(r['observed_annotation']) for r in baseline])
    expected = {}
    with native.open() as stream:
        for row in csv.DictReader(stream):
            if row['condition']=='cifar100n' and row['method']=='maxherding':
                expected['maxherding',int(row['budget'])] = float(row['one_nn'])
    for m in ('bootstrap','risk_only'):
        folder = histories/('cifar100n_'+m)
        local = first.copy()
        for path in sorted(folder.glob('query_*.npz')):
            with np.load(path) as r:
                np.testing.assert_array_equal(r['previous'],local)
                np.testing.assert_array_equal(r['annotations'],observed[eligible[r['chosen']]])
                local = np.r_[local,r['chosen']]
        ordered[m] = eligible[local]
        with (folder/'metrics.csv').open() as stream:
            for row in csv.DictReader(stream):
                expected[m,int(row['budget'])] = float(row['one_nn'])
    correct = {}
    for m,ids in ordered.items():
        if len(np.unique(ids)) != 2000:
            raise ValueError('Incomplete acquisition history')
        # Some Accelerate BLAS builds leave floating-point exception flags set.
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            sim = test @ train[ids].T
        if not np.isfinite(sim).all() or np.max(np.abs(sim)) > 1.00001:
            raise ValueError('Out-of-range cosine similarity')
        for b in BUDGETS:
            correct[m,b] = truth==observed[ids][np.argmax(sim[:,:b],axis=1)]
            np.testing.assert_allclose(100*correct[m,b].mean(),expected[m,b],atol=1e-9,rtol=0)
    rows = []
    for ref in ('maxherding','bootstrap'):
        changes = []
        for b in BUDGETS:
            diff=correct['risk_only',b].astype(float)-correct[ref,b]
            changes.append(diff)
            rows.append(dict(reference=ref,budget=b,**interval(diff,truth)))
        rows.append(dict(reference=ref,budget='primary_mean',**interval(np.mean(changes,axis=0),truth)))
    with output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    if selection_output is not None:
        train_truth = np.load(human/'clean.npy')
        with selection_output.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['method','budget','changed_labels','percent'],lineterminator='\n')
            writer.writeheader()
            for m,ids in ordered.items():
                for b in BUDGETS:
                    wrong = int(np.sum(observed[ids[:b]]!=train_truth[ids[:b]]))
                    writer.writerow(dict(method=m,budget=b,changed_labels=wrong,percent=100*wrong/b))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('bank','human','histories','native','output'):
        p.add_argument(field,type=Path)
    p.add_argument('--selection-output',type=Path)
    args=p.parse_args()
    analyze(args.bank,args.human,args.histories,args.native,args.output,args.selection_output)
