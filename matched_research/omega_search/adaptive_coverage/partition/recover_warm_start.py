"""Reuse the verified identical asym20/100 native model after a stalled initial fit."""
import csv
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path('/cs/labs/daphna/tomn/projects/cifar100_partition_weights_20261203')


def read(path):
    return json.loads(path.read_text())


def run():
    condition='asym20'
    completed=ROOT/'static_ablation'
    metrics=read(completed/'trajectories/asym20_partition_static/budget_0100/metrics.json')
    if (metrics['condition'],metrics['annotation_budget'],metrics['full_test_count'])!=(condition,100,10000):
        raise ValueError('Invalid source budget')
    for m in ('partition_population','partition_uniform'):
        path=ROOT/'acquisitions/runs'/condition/m
        with (path/'metrics.csv').open() as f:
            first=next(csv.DictReader(f))
        if first['membership_key']!=metrics['membership_key']:
            raise ValueError('Native warm-start memberships differ')
    key=metrics['classifier_training_key']
    candidate=ROOT/'model_cache'/key
    example=completed/'model_cache'/key
    source=read(example/'result.json')
    if (source['training_key']!=key or source['checkpoint_sha256']!=hashlib.sha256((example/'best.pt').read_bytes()).hexdigest()
            or source['test_predictions_sha256']!=hashlib.sha256((example/'test_predictions.npy').read_bytes()).hexdigest()):
        raise ValueError('Invalid source cache fingerprint')
    with np.load(completed/'acquisitions/runs/asym20/partition_static/history.npz') as h, np.load(example/'membership.npz') as group:
        np.testing.assert_array_equal(group['indices'],h['global_rows'][:100])
        np.testing.assert_array_equal(group['labels'][group['indices']],h['observed_labels'][:100])
    with (ROOT/'model_cache'/f'{key}.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if candidate.is_symlink() and candidate.resolve()==example.resolve():
            return
        if not candidate.is_dir() or {p.name for p in candidate.iterdir()}!={'training.jsonl'}:
            raise ValueError('Unexpected incomplete cache; leave it intact')
        quarantine=ROOT/'preserved_incomplete_cache'
        quarantine.mkdir(exist_ok=True)
        candidate.rename(quarantine/key)
        candidate.symlink_to(example,target_is_directory=True)
    record=dict(condition=condition,budget=100,source_method='partition_static',methods=['partition_population','partition_uniform'],
                membership_key=metrics['membership_key'],training_key=key,checkpoint_sha256=source['checkpoint_sha256'],
                test_predictions_sha256=source['test_predictions_sha256'],reason='Initial fit stopped at its first logged epoch. Original log preserved; original fitter verifies cached model and predictions again.')
    (ROOT/'warm_start_recovery.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Matched frozen training key, purchased membership and model artifacts; first-budget cache restored.')


if __name__=='__main__':
    run()
