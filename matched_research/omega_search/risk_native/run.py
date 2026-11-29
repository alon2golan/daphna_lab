"""Fit the unchanged native classifier to verified, already purchased risk-only prefixes."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

# sbatch stores its original script. Read the effective allocation before importing BLAS.
if os.environ.get('SLURM_JOB_ID'):
    threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    if sys.argv[1:] and sys.argv[1] in ('cifar100n', 'cifar100n_bootstrap', 'sym50'):
        threads = min(threads, 2)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(threads)

import numpy as np
from deep_al.vast_noisy.herding20261119 import worker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from snapshot_io import use_copied_inputs

PROJECTS = Path('/cs/labs/daphna/tomn/projects')
ROOT = PROJECTS / 'cifar100_risk_native_20261129'
STOCK = PROJECTS / 'cifar100_herding_20261119/study'
HUMAN = PROJECTS / 'cifar100n_expansion_20261129'
SPARSE = PROJECTS / 'cifar100_broadcast_margin_20261129/sparse'
CONDITIONS = ('cifar100n','clean','sym20','sym30','sym50','asym20','asym30','asym50')
HUMAN_CONTROL = 'cifar100n_bootstrap'


def reference(condition):
    return HUMAN / 'herding/reference' if condition == 'cifar100n' else STOCK


def prepare():
    plan = worker.checked_plan(STOCK)
    human = worker.checked_plan(reference('cifar100n'))
    np.testing.assert_array_equal(np.load(STOCK / 'inputs/eligible.npy'),
                                  np.load(reference('cifar100n') / 'inputs/eligible.npy'))
    clean = worker.source.read(STOCK / 'inputs/provenance.json')['files']['train.labels']
    np.testing.assert_array_equal(np.load(clean), np.load(HUMAN / 'inputs/clean.npy'))
    plan['noises']['cifar100n'] = human['noises']['cifar100n']
    tasks = []
    for cond in CONDITIONS:
        base = human if cond == 'cifar100n' else plan
        ref = next(t for t in base['tasks'] if t['condition'] == cond and t['method'] == 'maxherding')
        tasks.append(dict(ref,id=cond+'_risk_only',method='risk_only'))
    tasks.append(dict(tasks[0], id=HUMAN_CONTROL, method='bootstrap'))
    plan.update(tasks=tasks,methods=['risk_only','bootstrap'],requested_evaluations=len(tasks)*len(plan['budgets']))
    if not (ROOT / 'inputs').exists():
        (ROOT / 'inputs').symlink_to(STOCK / 'inputs', target_is_directory=True)
    worker.write(ROOT / 'plan.json', plan)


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


def find_task(plan, name):
    task_id = HUMAN_CONTROL if name == HUMAN_CONTROL else name+'_risk_only'
    return next(task for task in plan['tasks'] if task['id'] == task_id)


def run(name):
    use_copied_inputs(worker.evaluate.inputs)
    plan = worker.checked_plan(ROOT)
    task = find_task(plan, name)
    c = task['condition']
    arrays, eligible, _ = worker.load_data(ROOT, plan)
    rows, labels, metrics = history(plan, task, eligible)
    folder = ROOT / 'trajectories' / task['id']
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / 'acquisitions.tmp'
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('order', 'row_index', 'observed_annotation'))
        writer.writerows((j+1, int(i), int(y)) for j, (i,y) in enumerate(zip(rows, labels)))
    tmp.replace(folder/'acquisitions.csv')
    prior = worker.source.read(ROOT/'inputs/prior_fits.json')
    control = reference(c) / 'trajectories' / (c+'_maxherding') / 'budget_0100'
    first = worker.source.read(control/'metrics.json')
    if first['membership_key'] != metrics[0]['membership_key']:
        raise ValueError('First reference batch mismatch')
    prior[first['membership_key']] = str(control/'classifier/result.json')
    for m in metrics:
        b = int(m['budget'])
        remaining = eligible[~np.isin(eligible, rows[:b])]
        result = worker.evaluate.checkpoint(
            ROOT, folder/f'budget_{b:04d}', plan, task, arrays, rows[:b], labels[:b], remaining, prior,
        )
        if (result['membership_key'] != m['membership_key'] or result['full_test_count'] != 10000
                or abs(result['accuracy_1nn_percent']-float(m['one_nn'])) > .021):
            raise ValueError(f'Evaluator did not reproduce verified acquisition {b}')
        if b == 100:
            np.testing.assert_allclose(first['classifier_accuracy_percent'], result['classifier_accuracy_percent'])
        print(c,b,result['classifier_accuracy_percent'],result['accuracy_1nn_percent'],flush=True)
        with worker.lock(ROOT/'summary.lock'):
            worker.summary(ROOT,plan)
    worker.write(folder/'trajectory.json',dict(task, annotation_budget=len(rows),query_batches=len(metrics),
                                               source=str(SPARSE/'results'/task['id'])))
    with worker.lock(ROOT/'summary.lock'):
        worker.summary(ROOT,plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','verify',HUMAN_CONTROL,*CONDITIONS))
    parser.add_argument('verify_condition',choices=(HUMAN_CONTROL,*CONDITIONS),nargs='?')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'verify':
        plan = worker.checked_plan(ROOT)
        task = find_task(plan, args.verify_condition)
        rows, labels, metrics = history(plan,task,np.load(ROOT/'inputs/eligible.npy'))
        print(task['condition'],len(rows),'ordered purchases,',len(metrics),'verified membership hashes')
    else:
        run(args.action)
