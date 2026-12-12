"""Independent symmetric-noise confirmation on the exact original feature banks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / 'prototype_maxherding_20261211/confirmation'
sys.path.insert(0, str(ORIGINAL))
import fresh

BANKS = ('byol', 'simclr')
CANDIDATE = 'agreement_pc'


def prepare(bank):
    _, src, view, eligible, original, _, test_labels = fresh.t.archive(bank)
    assert len(test_labels) == 10000 and 'cifar100n' in original
    audit = fresh.t.read(ROOT/bank/'order_audit.json')
    assert audit['eligible_sha256'] == fresh.t.sha(src/'inputs/eligible.npy')
    with np.load(ROOT/bank/'orders'/(CANDIDATE+'.npz')) as bundle:
        indices, rows = bundle['local'], bundle['rows']
    np.testing.assert_array_equal(rows, eligible[indices])
    digest = hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()
    assert len(np.unique(rows)) == len(rows) == audit['arms'][CANDIDATE]['unit_replay'] == 1400
    assert digest == audit['arms'][CANDIDATE]['order_sha256']
    for draw in fresh.DRAWS:
        ref = ORIGINAL/str(draw)/bank
        out = ROOT/'confirmation'/str(draw)/bank
        out.mkdir(parents=True, exist_ok=True)
        meta = fresh.t.read(ref/'manifest.json')
        assert meta['bank'] == bank and meta['draw'] == draw
        assert meta['feature_sha256'] == fresh.t.sha(view/'train_features.npy')
        assert meta['test_sha256'] == fresh.t.sha(view/'test_targets.npy')
        fresh.link(out/'inputs', ref/'inputs')
        for condition in fresh.RATES:
            noise = Path(meta['noise_paths'][condition])
            assert fresh.t.sha(noise) == meta['annotations'][condition] != original[condition][1]
            truth = np.load(original['clean'][0]); observed = np.load(noise)
            assert observed.shape == truth.shape == (50000,)
            assert np.count_nonzero(truth != observed) == 500*int(condition[3:])
            dest = out/'orders'/condition
            dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/(CANDIDATE+'.npz'), local=indices, rows=rows, known=observed[rows])
        meta['orders'][CANDIDATE] = digest
        (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['fresh-prepare','fresh-fit']); parser.add_argument('argument')
    args=parser.parse_args()
    if args.stage == 'fresh-prepare':
        assert args.argument in BANKS
        prepare(args.argument)
    else:
        fresh.ROOT=ROOT/'confirmation'
        fresh.BANKS=BANKS
        fresh.CORE=(CANDIDATE,)
        fresh.fit(int(args.argument))
