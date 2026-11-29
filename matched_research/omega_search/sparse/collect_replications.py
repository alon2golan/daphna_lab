"""Export 40k rows only when all three arms report the same seed, budget and annotation pool."""
import argparse
import csv
import json
from pathlib import Path


def collect(root, output, fresh_noise=False):
    paired = []
    seeds = (20261215,20261216) if fresh_noise else (20261207,20261208)
    for seed in seeds:
        trial = root/str(seed)
        if not (trial/'inputs.json').exists() or (not fresh_noise and not (trial/'verified_0500.json').exists()):
            continue
        info = json.loads((trial/'inputs.json').read_text())
        if info['seed'] != seed or info['rows'] != (45000 if fresh_noise else 40000):
            raise ValueError('Population changed')
        if not fresh_noise and info['overlap_with_other'] != 35576:
            raise ValueError('Subpool overlap differs')
        cells = {}
        for file in sorted(trial.glob('*/metrics.csv')):
            with file.open() as stream:
                for row in csv.DictReader(stream):
                    key = (row['condition'],int(row['budget']))
                    if int(row['seed']) != seed or int(row['test_count']) != 10000:
                        raise ValueError('Mismatched seed or evaluation')
                    arms = cells.setdefault(key,{})
                    if row['method'] in arms:
                        raise ValueError('Duplicate row')
                    arms[row['method']] = row
        for (condition,budget),arms in sorted(cells.items()):
            if set(arms) != {'maxherding','bootstrap','risk_only'}:
                continue
            if len({r['annotation_sha256'] for r in arms.values()}) != 1:
                raise ValueError('Mismatched annotation pool')
            if budget == 100 and len({r['membership_key'] for r in arms.values()}) != 1:
                raise ValueError('Different first batch within a pool')
            acc = {k:round(float(r['one_nn']),5) for k,r in arms.items()}
            paired.append(dict(seed=seed,condition=condition,budget=budget,**acc,
                               vs_maxherding_pp=round(acc['risk_only']-acc['maxherding'],5),
                               vs_bootstrap_pp=round(acc['risk_only']-acc['bootstrap'],5),
                               annotation_sha256=arms['risk_only']['annotation_sha256'],
                               eligible_training_rows_sha256=info['eligible_training_rows_sha256']))
    if paired:
        tmp = output.with_suffix('.tmp')
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=paired[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(paired)
        tmp.replace(output)
    print(len(paired),'complete pairs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--fresh-noise', action='store_true')
    args = p.parse_args()
    collect(args.root,args.output,args.fresh_noise)
