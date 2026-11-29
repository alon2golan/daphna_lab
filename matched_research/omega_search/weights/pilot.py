"""Reduced-pool paired 1NN acquisition pilot and fixed-trajectory error diagnostic."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from weights import rank_probabilities, target_weights


CONDITIONS = ('clean', 'sym20', 'sym30', 'sym50', 'asym20', 'asym30', 'asym50', 'cifar100n')
NATIVE_GEOMETRY = 'ed0b51ad0decfd2d10e99f89ee38503f3cebfe85e024b388c7b3a70ec025e9ee'


def load_inputs(bank, archive, human):
    train, test = (np.load(bank / f'{s}_features.npy') for s in ('train', 'test'))
    train /= np.linalg.norm(train, axis=1, keepdims=True)
    test /= np.linalg.norm(test, axis=1, keepdims=True)
    truth = np.load(bank / 'train_targets.npy')
    np.testing.assert_array_equal(truth, np.load(human / 'clean.npy'))
    labels = {c: np.load(archive / 'inputs' / f'{c}_observed.npy') for c in CONDITIONS[:-1]}
    labels['cifar100n'] = np.load(human / 'human.npy')
    np.testing.assert_array_equal(truth, labels['clean'])
    return train, test, np.load(bank / 'test_targets.npy'), labels


def auc(score, error):
    # Mann–Whitney rank statistic; adjacent equal values receive their mean rank.
    unique, indices, counts = np.unique(score, return_inverse=True, return_counts=True)
    del unique
    ranks = np.cumsum(counts) - (counts - 1) / 2
    n1, n0 = int(error.sum()), int((~error).sum())
    return (ranks[indices[error]].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def top_decile(score, error):
    k = len(score) // 10
    cutoff = np.partition(score, -k)[-k]
    above, tied = score > cutoff, score == cutoff
    return (error[above].sum() + (k - above.sum()) * error[tied].mean()) / k


def trust_uncertainty(similarity, labels, predictions):
    """Negative released default TrustScore; classes with fewer than two have infinite radius."""
    classes = np.arange(labels.max() + 1)
    second_dist = np.full((len(similarity), len(classes)), np.inf)
    counts = np.bincount(labels, minlength=len(classes))
    for c in classes[counts >= 2]:
        within = similarity[:, labels == c]
        near = np.partition(within, -2, axis=1)[:, -2]
        second_dist[:, c] = np.sqrt(np.maximum(0., 2 - 2 * near))
    rows = np.arange(len(similarity))
    own = second_dist[rows, predictions].copy()
    second_dist[rows, predictions] = np.inf
    return -second_dist.min(axis=1) / (own + 1e-12), bool(np.all(counts >= 2))


def diagnostic(train, test, truth, labels, args, writer):
    path = args.archive / 'trajectories/clean_maxherding/selected_indices.npy'
    acquired = np.load(path)
    sim = test @ train[acquired].T
    for m in (400, 800, 1200, 1600, 2000):
        ranking = np.argsort(-sim[:, :m], kind='stable', axis=1)
        distances = np.sqrt(np.maximum(0., 2 - 2 * np.take_along_axis(sim, ranking[:, :2], axis=1)))
        distance_ratio = np.divide(distances[:, 0], distances[:, 1], out=np.ones(len(truth)), where=distances[:, 1] > 0)
        for condition, observation in labels.items():
            ordered = observation[acquired[ranking]]
            error = ordered[:, 0] != truth
            differs = ordered[:, 1:] != ordered[:, :1]
            risk = differs @ rank_probabilities(m)
            first_rival = differs.argmax(axis=1) + 1
            rival_anchor = ranking[np.arange(len(truth)), first_rival]
            rival_distance = np.sqrt(np.maximum(0., 2 - 2 * sim[np.arange(len(truth)), rival_anchor]))
            rival_ratio = np.divide(distances[:, 0], rival_distance, out=np.ones(len(truth)), where=rival_distance > 0)
            rival_ratio[~differs.any(axis=1)] = 0
            scores = {'bootstrap': risk, 'second': differs[:, 0], 'distance': distances[:, 0],
                      'distance_ratio': distance_ratio, 'nearest_rival_ratio': rival_ratio,
                      'five_neighbor_disagreement': differs[:, :4].mean(axis=1),
                      'ten_neighbor_disagreement': differs[:, :9].sum(axis=1) / 10}
            trust, supported = trust_uncertainty(sim[:, :m], observation[acquired[:m]], ordered[:, 0])
            scores['trust_released' if supported else 'trust_sparse_extension'] = trust
            for name, score in scores.items():
                writer.writerow((condition, m, len(truth), int(error.sum()), (1 - error.mean()) * 100,
                                 name, auc(score, error), top_decile(score, error)))


def pilot(train, test, truth, labels, args, writer):
    geometry_path = args.archive / 'geometry.py'
    if hashlib.sha256(geometry_path.read_bytes()).hexdigest() != NATIVE_GEOMETRY:
        raise ValueError('Native greedy selector source mismatch')
    src = importlib.util.spec_from_file_location('native_geometry', geometry_path)
    native = importlib.util.module_from_spec(src)
    src.loader.exec_module(native)
    eligible = np.load(args.archive / 'inputs/eligible.npy')
    pool = np.sort(np.random.default_rng(args.pool_seed).choice(eligible, 5000, replace=False))
    points = train[pool]
    similarity = np.exp(-np.maximum(0., 2. - 2 * (points @ points.T)))
    np.fill_diagonal(similarity, 1.)
    test_sim = test @ points.T
    unit_query = native.dense_select(similarity, [], None, 2000, np.ones(len(pool)))[0]
    for method in ('maxherding', 'bootstrap', 'second'):
        for condition, observation in labels.items():
            acquired = unit_query[:100].copy()
            for budget in range(100, 2001, 100):
                if method == 'maxherding':
                    acquired = unit_query[:budget]
                elif budget > 100:
                    omega = target_weights(similarity, acquired, observation[pool[acquired]], method)
                    chosen, _ = native.dense_select(similarity, acquired, None, 100, omega)
                    acquired = np.r_[acquired, chosen]
                nearest = acquired[np.argmax(test_sim[:, acquired], axis=1)]
                accuracy = np.mean(observation[pool[nearest]] == truth) * 100
                writer.writerow((method, condition, budget, accuracy))
            print(method, condition, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['diagnostic', 'pilot'])
    for name in ('bank', 'archive', 'human', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--pool-seed', type=int, default=20261129)
    args = p.parse_args()
    inputs = load_inputs(args.bank, args.archive, args.human)
    with args.output.open('w', newline='', buffering=1) as out:
        writer = csv.writer(out)
        if args.mode == 'diagnostic':
            writer.writerow(('condition', 'budget', 'test_rows', 'num_1nn_errors', '1nn_accuracy_percent',
                             'score', 'error_auroc', 'top_decile_precision'))
            diagnostic(*inputs, args, writer)
        else:
            writer.writerow(('method', 'condition', 'budget', '1nn_accuracy_percent'))
            pilot(*inputs, args, writer)
