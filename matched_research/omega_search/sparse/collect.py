"""Collect currently verified CPU rows and pair each with full-pool 1NN controls."""
import argparse
import csv
import json
from pathlib import Path


def collect(root, output):
    project = root.parents[1]
    stock = project/'cifar100_herding_20261119/study'
    followup = project/'cifar100_js_followup_20261120/study'
    human = project/'cifar100n_expansion_20261129'
    native_plan = json.loads((stock/'plan.json').read_text())
    human_plan = json.loads((human/'herding/reference/plan.json').read_text())
    native = ('maxherding', 'uherding', 'js', 'broadcast_js')
    controls = (*native, 'bootstrap', 'midpoint_margin')
    entries = []
    scores = {}
    for file in sorted((root/'results').glob('*/metrics.csv')):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                condition, method = row['condition'], row['method']
                b, accuracy = int(row['budget']), float(row['one_nn'])
                plan = human_plan if condition == 'cifar100n' else native_plan
                if (int(row['test_count']) != 10000 or int(row['seed']) != plan['seed']
                        or b not in plan['budgets'] or not 0 <= accuracy <= 100
                        or row['annotation_sha256'] != plan['noises'][condition]['observed_sha256']):
                    raise ValueError('Mismatched evaluation or annotation pool')
                key = condition, b, method
                if key in scores:
                    raise ValueError('Duplicate metric')
                run_id = condition+'_'+method
                family = (project/'cifar100_omega_bootstrap_20261129' if method in ('bootstrap','second')
                          else root.parent/run_id)
                full = family/'trajectories'/run_id/f'budget_{b:04d}/metrics.json'
                row['dense_membership_matched'] = ''
                if full.is_file():
                    dense = json.loads(full.read_text())
                    if (row['membership_key'] != dense['membership_key']
                            or abs(accuracy - dense['accuracy_1nn_percent']) > .021):
                        raise ValueError(f'Sparse vs native mismatch at {full}')
                    row['dense_membership_matched'] = 1
                scores[key] = accuracy
                entries.append(row)
    for row in entries:
        c, b = row['condition'], int(row['budget'])
        for ref in controls:
            if ref in native and (c,b,ref) not in scores:
                family = followup if ref == 'broadcast_js' else stock
                if c == 'cifar100n':
                    family = human/'herding'/('js' if ref == 'broadcast_js' else 'reference')
                file = family/'trajectories'/f'{c}_{ref}'/f'budget_{b:04d}/metrics.json'
                if file.is_file():
                    metrics = json.loads(file.read_text())
                    if metrics['annotation_budget'] != b or metrics['full_test_count'] != 10000:
                        raise ValueError('Reference budget or test set changed')
                    scores[c,b,ref] = metrics['accuracy_1nn_percent']
            score = scores.get((c,b,ref))
            row['vs_'+ref+'_pp'] = '' if score is None else round(float(row['one_nn']) - score, 5)
    if entries:
        tmp = output.with_suffix('.tmp')
        with tmp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=entries[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(entries)
        tmp.replace(output)
    print(len(entries), 'candidate rows')


if __name__ == '__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('root', type=Path)
    arg.add_argument('output', type=Path)
    args = arg.parse_args()
    collect(args.root.resolve(), args.output)
