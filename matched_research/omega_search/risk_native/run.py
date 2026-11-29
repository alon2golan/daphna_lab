"""Fit the unchanged native classifier to verified, already purchased risk-only prefixes."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

# sbatch stores its original script. Read the effective allocation before importing BLAS.
if os.environ.get('SLURM_JOB_ID'):
    threads = min(2, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(threads)

import numpy as np
from deep_al.vast_noisy.herding20261119 import worker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from snapshot_io import use_copied_inputs

PROJECTS = Path('/cs/labs/daphna/tomn/projects')
ROOT = PROJECTS / 'cifar100_risk_native_20261129'
SPLIT_ROOT = PROJECTS / 'cifar100_split_native_20261129'
STOCK = PROJECTS / 'cifar100_herding_20261119/study'
HUMAN = PROJECTS / 'cifar100n_expansion_20261129'
SPARSE = PROJECTS / 'cifar100_broadcast_margin_20261129/sparse'
CONDITIONS = ('cifar100n','clean','sym20','sym30','sym50','asym20','asym30','asym50')
HUMAN_CONTROL = 'cifar100n_bootstrap'
SPLIT_CONDITIONS = ('sym30','sym50','cifar100n')


def reference(condition):
    return HUMAN / 'herding/reference' if condition == 'cifar100n' else STOCK


def verify_split_reference(condition, native):
    broadcast = HUMAN / 'herding/js' if condition == 'cifar100n' else PROJECTS / 'cifar100_js_followup_20261120/study'
    control = worker.source.read(broadcast / 'plan.json')
    if control['reference_root'] != str(reference(condition)):
        raise ValueError('Broadcast JS points to a different native study')
    for key in ('budgets','epochs','seed','eligible_count','test_count','validation_count','geometry_ready','input_sha256'):
        if native[key] != control[key]:
            raise ValueError(f'Broadcast JS mismatch in {key}')


def prepare(root, arms):
    plan = worker.checked_plan(STOCK)
    human = worker.checked_plan(reference('cifar100n'))
    np.testing.assert_array_equal(np.load(STOCK / 'inputs/eligible.npy'),
                                  np.load(reference('cifar100n') / 'inputs/eligible.npy'))
    clean = worker.source.read(STOCK / 'inputs/provenance.json')['files']['train.labels']
    np.testing.assert_array_equal(np.load(clean), np.load(HUMAN / 'inputs/clean.npy'))
    plan['noises']['cifar100n'] = human['noises']['cifar100n']
    tasks = []
    for cond, method in arms:
        base = human if cond == 'cifar100n' else plan
        if method == 'split_js':
            verify_split_reference(cond, plan)
        ref = next(t for t in base['tasks'] if t['condition'] == cond and t['method'] == 'maxherding')
        tasks.append(dict(ref,id=cond+'_'+method,method=method))
    plan.update(tasks=tasks,methods=list(dict.fromkeys(t['method'] for t in tasks)),
                requested_evaluations=len(tasks)*len(plan['budgets']))
    if not (root / 'inputs').exists():
        (root / 'inputs').symlink_to(STOCK / 'inputs', target_is_directory=True)
    worker.write(root / 'plan.json', plan)


def history(plan, task, eligible):
    c = task['condition']
    folder = SPARSE / 'results' / task['id']
    with (folder / 'metrics.csv').open() as handle:
        metrics = list(csv.DictReader(handle))
    if [int(r['budget']) for r in metrics] != plan['budgets']:
        raise ValueError('Incomplete saved acquisition history')
    noise = plan['noises'][c]
    oracle = worker.AcquiredOracle(noise['observed_path'], eligible, noise['observed_sha256'])
    control = reference(c) / 'trajectories' / (c+'_maxherding')
    chosen_all = np.empty(0, dtype=np.int64)
    labels = np.empty(0, dtype=np.int64)
    for row in metrics:
        b = int(row['budget'])
        if b == 100:
            with np.load(control / 'query_01.npz') as q:
                chosen = q['local_indices']
                saved = q['observed_annotations']
                np.testing.assert_array_equal(chosen, np.load(SPARSE / 'cache/first.npy'))
                np.testing.assert_array_equal(eligible[chosen], q['indices'])
        else:
            with np.load(folder / f'query_{b:04d}.npz') as q:
                np.testing.assert_array_equal(q['previous'], chosen_all)
                chosen = q['chosen']
                saved = q['annotations']
        if chosen.shape != (100,) or np.any(chosen < 0) or np.any(chosen >= len(eligible)):
            raise ValueError('Invalid purchased indices')
        answers = oracle.query(eligible[chosen])
        np.testing.assert_array_equal(answers, saved)
        chosen_all = np.r_[chosen_all, chosen]
        labels = np.r_[labels, answers]
        if (row['method'] != task['method'] or row['condition'] != c or int(row['test_count']) != 10000
                or int(row['seed']) != plan['seed'] or row['annotation_sha256'] != noise['observed_sha256']
                or row['membership_key'] != worker.study.membership_key(eligible[chosen_all], labels)):
            raise ValueError(f'Failed provenance at {c}, budget {b}')
    return eligible[chosen_all], labels, metrics


def find_task(plan, task_id):
    return next(task for task in plan['tasks'] if task['id'] == task_id)


def run(task_id, root):
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(root)
    task = find_task(plan, task_id)
    c = task['condition']
    arrays, eligible, _ = worker.load_data(root, plan)
    rows, labels, metrics = history(plan, task, eligible)
    folder = root / 'trajectories' / task['id']
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / 'acquisitions.tmp'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('order', 'row_index', 'observed_annotation'))
        writer.writerows((j+1, int(i), int(y)) for j, (i,y) in enumerate(zip(rows, labels)))
    tmp.replace(folder/'acquisitions.csv')
    prior = worker.source.read(root/'inputs/prior_fits.json')
    control = reference(c) / 'trajectories' / (c+'_maxherding') / 'budget_0100'
    first = worker.source.read(control/'metrics.json')
    if first['membership_key'] != metrics[0]['membership_key']:
        raise ValueError('First reference batch mismatch')
    prior[first['membership_key']] = str(control/'classifier/result.json')
    for m in metrics:
        b = int(m['budget'])
        remaining = eligible[~np.isin(eligible, rows[:b])]
        result = worker.evaluate.checkpoint(
            root, folder/f'budget_{b:04d}', plan, task, arrays, rows[:b], labels[:b], remaining, prior,
        )
        if (result['membership_key'] != m['membership_key'] or result['full_test_count'] != 10000
                or abs(result['accuracy_1nn_percent']-float(m['one_nn'])) > .021):
            raise ValueError(f'Evaluator did not reproduce verified acquisition {b}')
        if b == 100:
            np.testing.assert_allclose(first['classifier_accuracy_percent'], result['classifier_accuracy_percent'])
        print(c,b,result['classifier_accuracy_percent'],result['accuracy_1nn_percent'],flush=True)
        with worker.lock(root/'summary.lock'):
            worker.summary(root,plan)
    worker.write(folder/'trajectory.json',dict(task, annotation_budget=len(rows),query_batches=len(metrics),
                                               source=str(SPARSE/'results'/task['id'])))
    with worker.lock(root/'summary.lock'):
        worker.summary(root,plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=('risk','split'), default='risk')
    parser.add_argument('action', choices=('prepare','verify',HUMAN_CONTROL,*CONDITIONS))
    parser.add_argument('verify_condition',choices=(HUMAN_CONTROL,*CONDITIONS),nargs='?')
    args = parser.parse_args()
    if args.study == 'split':
        root = SPLIT_ROOT
        arms = [(c, 'split_js') for c in SPLIT_CONDITIONS]
        default_method = 'split_js'
    else:
        root = ROOT
        arms = [(c, 'risk_only') for c in CONDITIONS] + [('cifar100n','bootstrap')]
        default_method = 'risk_only'
    if args.action == 'prepare':
        prepare(root, arms)
    else:
        name = args.verify_condition if args.action == 'verify' else args.action
        task_id = name if name == HUMAN_CONTROL else f'{name}_{default_method}'
        if task_id not in (f'{c}_{m}' for c, m in arms):
            parser.error('Condition is outside the chosen study')
        if args.action == 'verify':
            plan = worker.checked_plan(root)
            task = find_task(plan, task_id)
            rows, labels, metrics = history(plan,task,np.load(root/'inputs/eligible.npy'))
            print(task['id'],len(rows),'ordered purchases,',len(metrics),'verified membership hashes')
        else:
            run(task_id, root)
