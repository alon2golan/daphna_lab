"""Full 45k CPU acquisitions with the validated sparse selector and native 1NN evaluator."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from deep_al.vast_noisy.herding_js_followup20261120 import worker

from prepare import ORIGINAL, PROJECTS, ROOT, verify_stronger_weights
from selector import Continuation

ARMS = ('rank_broadcast', 'risk_only', 'bootstrap', 'robust_margin', 'midpoint_margin', 'second')
CONDITIONS = ('clean', 'cifar100n', 'sym50', 'asym50', 'sym30', 'asym30', 'sym20', 'asym20')
HERE = Path(__file__).resolve().parent
SOURCE = HERE/'scores' if (HERE/'scores').is_dir() else HERE.parent
HUMAN = PROJECTS/'cifar100n_expansion_20261129'


def load_source(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(index):
    original_count = len(ARMS)*len(CONDITIONS)
    if index < original_count:
        arm = ARMS[index % len(ARMS)]
        condition = CONDITIONS[index // len(ARMS)]
    elif index < original_count + len(CONDITIONS):
        arm = 'split_js'
        condition = CONDITIONS[index-original_count]
    elif index < original_count + 3 * len(CONDITIONS):
        extra = index - original_count - len(CONDITIONS)
        arm = ('takeover', 'takeover_uniform')[extra % 2]
        condition = ('sym30', 'sym50', 'sym20', 'cifar100n', 'clean', 'asym20', 'asym30', 'asym50')[extra // 2]
    else:
        arm = 'broadcast_only'
        condition = CONDITIONS[index - original_count - 3 * len(CONDITIONS)]
    base = HUMAN/'herding/js' if condition == 'cifar100n' else ORIGINAL
    plan = worker.reference.checked_plan(base)
    checked = json.loads((ROOT/'verified.json').read_text())
    if len(checked['matched']) != 4*19:
        raise ValueError('Full native replay checks are incomplete')
    if index == 0 and not (ROOT/'verified_extra.json').is_file():
        verify_stronger_weights()
    state = Continuation(ROOT/'cache')
    arrays, eligible, cfg = worker.reference.load_data(base, plan)
    provenance = json.loads((base/'inputs/provenance.json').read_text())
    truth_path = provenance['files']['test.labels']
    if worker.adapters.manifests.file_hash(truth_path) != provenance['sha256']['test.labels']:
        raise ValueError('Clean test labels changed')
    truth = np.load(truth_path)
    if condition == 'cifar100n':
        clean = np.load(provenance['files']['train.labels'])
        np.testing.assert_array_equal(clean, np.load(HUMAN/'inputs/clean.npy'))
    noise = plan['noises'][condition]
    oracle = worker.AcquiredOracle(noise['observed_path'], eligible, noise['observed_sha256'])
    matrix = worker.reference.similarity(plan)
    graph_arm = arm in ('rank_broadcast','midpoint_margin','robust_margin','split_js','broadcast_only')
    if graph_arm:
        graph = worker.geometry.load(plan['geometry'], 'teacher')
        sys.path.insert(0, str(SOURCE/'disagreement'))
        broadcast = load_source('broadcast_scores', SOURCE/'disagreement/run.py')
    else:
        sys.path.insert(0, str(SOURCE/'weights'))
        from weights import target_weights
        if arm in ('risk_only', 'takeover'):
            risk = load_source('risk_only_score', SOURCE/'unit_risk/risk_only.py')
        if arm.startswith('takeover'):
            normalize = load_source('takeover_normalization', SOURCE/'takeover/normalization.py')
    first = np.load(ROOT/'cache/first.npy')
    control = Path(plan['reference_root'])/'trajectories'/f'{condition}_maxherding'
    with np.load(control/'query_01.npz') as item:
        np.testing.assert_array_equal(first, item['local_indices'])
        np.testing.assert_array_equal(eligible[first], item['indices'])
    train = worker.adapters.unit_features(arrays['train.features'][eligible])
    test = worker.adapters.unit_features(arrays['test.features'])
    folder = ROOT/'results'/f'{condition}_{arm}'
    folder.mkdir(parents=True, exist_ok=True)
    history = first.copy()
    observations = oracle.query(eligible[first])
    metrics = []
    for budget in plan['budgets']:
        if budget > 100:
            file = folder/f'query_{budget:04d}.npz'
            if file.is_file():
                with np.load(file) as item:
                    np.testing.assert_array_equal(item['previous'], history)
                    picked = item['chosen']
                    answers = oracle.query(eligible[picked])
                    np.testing.assert_array_equal(answers, item['annotations'])
                    for i in picked:
                        state.add(i)
            else:
                if arm == 'broadcast_only':
                    task = dict(weight='broadcast_js', broadcast='both', rounds=3)
                    native_weight, _ = worker.core.acquisition_weights(graph, history, observations, cfg.MODEL.NUM_CLASSES, task)
                    weight = native_weight - 1.0
                    if not np.any(weight > 0):
                        weight = np.ones(len(eligible))
                elif graph_arm:
                    weight, _ = broadcast.weights(graph, history, observations, cfg.MODEL.NUM_CLASSES, {'method': arm})
                elif arm == 'risk_only':
                    weight = risk.risk_weight(arm, matrix, history, observations)
                elif arm.startswith('takeover'):
                    u = (target_weights(matrix, history, observations, "bootstrap") - 1
                         if arm == "takeover" else np.ones(len(eligible)))
                    weight = normalize.sparse_weights(state, u)
                else:
                    weight = target_weights(matrix, history, observations, arm)
                picked, gains = state.query(weight)
                answers = oracle.query(eligible[picked])
                worker.study.save_npz(file, previous=history, chosen=picked, annotations=answers, gains=gains)
            history = np.r_[history, picked]
            observations = np.r_[observations, answers]
        predictions, _ = worker.evaluate.one_nn(train[history], observations, test, device='cpu')
        accuracy = 100 * float(np.mean(predictions == truth))
        if budget == 100:
            original = json.loads((control/'budget_0100/metrics.json').read_text())['accuracy_1nn_percent']
            if abs(accuracy-original) > .021:
                raise ValueError(f'First-batch 1NN differs: {accuracy} vs {original}')
        metrics.append(dict(condition=condition, method=arm, budget=budget, one_nn=accuracy,
                            seed=plan['seed'], test_count=len(truth), annotation_sha256=noise['observed_sha256'],
                            membership_key=worker.study.membership_key(eligible[history], observations)))
        tmp = folder/'metrics.tmp'
        with tmp.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=metrics[0]); writer.writeheader(); writer.writerows(metrics)
        tmp.replace(folder/'metrics.csv')
        print(condition, arm, budget, accuracy, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('index', choices=range(80), type=int)
    run(p.parse_args().index)
