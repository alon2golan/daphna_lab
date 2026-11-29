"""Check error-detection metrics against the released Google TrustScore program."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from pilot import auc, load_inputs, top_decile, trust_uncertainty


def run(args):
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != '650f73678d3d80370adb54def2091ccbf4a84d76d13d0713334348e7a91c9e86':
        raise ValueError('Trust Score source hash mismatch')
    spec = importlib.util.spec_from_file_location('trust_release', args.source)
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    train, test, truth, labels = load_inputs(args.bank, args.archive, args.human)
    history = np.load(args.archive / 'trajectories/clean_maxherding/selected_indices.npy')
    with args.output.open('w', newline='', buffering=1) as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(('condition','budget','count','published_auroc','published_precision','max_score_difference'))
        for m in (400, 800, 1200, 1600, 2000):
            anchors = train[history[:m]]
            sim = test @ anchors.T
            nearest = sim.argmax(axis=1)
            for condition, observed in labels.items():
                y = observed[history[:m]]
                if np.bincount(y, minlength=100).min() < 2:
                    continue
                pred = y[nearest]
                uncertainty, valid = trust_uncertainty(sim, y, pred)
                assert valid
                model = release.TrustScore()
                model.fit(anchors, y)
                actual = -model.get_score(test, pred).astype(float)
                np.testing.assert_allclose(actual, uncertainty, rtol=2e-5, atol=1e-6)
                errors = pred != truth
                writer.writerow((condition,m,len(truth),auc(actual,errors),top_decile(actual,errors),
                                 np.max(np.abs(uncertainty-actual))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','archive','human','source','output'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
