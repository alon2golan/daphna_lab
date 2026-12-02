"""Repeat the matched reduced-pool experiment on fresh pools and synthetic labels."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'unit_risk'))
from replicate import make_provider, run

SEEDS = (20261221, 20261222)
METHODS = ('maxherding', 'bootstrap', 'backup_plurality', 'backup_consensus')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('bank', 'archive', 'human'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('seed', type=int, choices=SEEDS)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    bank = json.loads((args.bank / 'inputs.json').read_text())
    for key, digest in bank['bank_sha256'].items():
        if hashlib.sha256((args.bank / f'{key}.npy').read_bytes()).hexdigest() != digest:
            raise ValueError(f'Feature-bank input digest mismatch: {key}')
    if hashlib.sha256((args.bank / 'superclasses.json').read_bytes()).hexdigest() != bank['superclasses_sha256']:
        raise ValueError('Changed superclass definition')
    # The pilot imports the original bootstrap module under the name `weights`.
    spec = importlib.util.spec_from_file_location('agreement_weights', HERE.parent / 'weights.py')
    agreement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agreement)
    provider = make_provider(args.bank, args.archive, args.seed, args.output.with_suffix('.json'))
    run(args.bank, args.archive, args.human, args.seed, args.output, methods=METHODS,
        extra_weight=lambda method, matrix, bought, labels: agreement.target_weights(matrix, bought, labels, method),
        synthetic_labels=provider)


if __name__ == '__main__':
    main()
