"""Pair native heads with the recorded published NPC end-to-end filtered classifier."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from choose import ROOT, P, BANKS, sha


def collect(bank):
    folder = ROOT / bank
    cifar = bank != 'imagenet50'
    old = P / 'cifar100_covsplit_20261208' / bank if cifar else P / 'imagenet50_covsplit_20261208'
    if bank == 'byol':
        fits = P / 'cifar100_published_controls_45k_20261129/runs'
    elif bank == 'simclr':
        fits = old / 'npc_reference/runs'
    else:
        fits = old / 'npc_reference'
    eligible = np.load(old / 'inputs/eligible.npy')
    audit = json.loads((folder / 'order_audit.json').read_text())
    assert sha(old / 'inputs/eligible.npy') == audit['eligible_sha256']
    candidate = pd.read_csv(folder / 'accuracy.csv')
    shared = pd.read_csv(folder / 'mlp_paired.csv')
    output = []
    for row in candidate.itertuples(index=False):
        if cifar:
            plan = json.loads((old / 'plan.json').read_text())
            annotations = Path(plan['noises'][row.condition]['observed_path'])
        else:
            annotations = old / 'inputs' / (row.condition + '.npy')
        assert sha(annotations) == row.annotation_sha256
        observed = np.load(annotations)
        for method in ('npc', 'weighted_npc'):
            ckpt = fits / row.condition / method / 'fits' / f'{row.budget:05d}'
            if not (ckpt / 'baseline_result.json').exists():
                subset = shared[(shared.condition == row.condition) & (shared.budget == row.budget) & (shared.reference == method)]
                assert subset.empty, f'Missing released fit {ckpt} for available archive order'
                continue
            result = json.loads((ckpt / 'baseline_result.json').read_text())
            assert result['budget'] == row.budget and result['fit_inputs_sha256'] == sha(ckpt / 'fit_inputs.npz')
            with np.load(ckpt / 'fit_inputs.npz', allow_pickle=True) as history:
                indices = history['acquired_indices']
                assert indices.min() >= 0 and indices.max() < len(eligible)
                bought = eligible[indices]
                known = history['observed_labels']
                assert len(bought) == len(np.unique(bought)) == row.budget
                assert int(history['base_keep'].sum()) == result['kept']
                np.testing.assert_array_equal(known, observed[bought])
            if cifar:
                check = json.loads((ckpt / 'paired_metrics.json').read_text())
                assert (check['seed'], check['eligible_sha256'], check['annotation_sha256'], check['test_count']) == (0, audit['eligible_sha256'], row.annotation_sha256, row.test_count)
                assert (check['released_linear'], check['method'], check['budget']) == (result['accuracy'], method, row.budget)
                with np.load(ckpt / 'global_history.npz') as hist:
                    np.testing.assert_array_equal(hist['global_rows'], bought)
                    np.testing.assert_array_equal(hist['observed_labels'], known)
            else:
                order = old / 'orders' / row.condition / (method + '.npz')
                if not order.exists():
                    order = order.with_name(method + '.partial.npz')
                with np.load(order) as hist:
                    np.testing.assert_array_equal(hist['rows'][:row.budget], bought)
            output.append(dict(bank=bank, condition=row.condition, budget=row.budget, seed=row.seed,
                annotation_sha256=row.annotation_sha256, source_fit_inputs_sha256=result['fit_inputs_sha256'],
                candidate_mlp=row.mlp, reference=method, kept=result['kept'], released_filtered_accuracy=result['accuracy'],
                delta_pp=round(row.mlp-result['accuracy'],6)))
    pd.DataFrame(output).to_csv(folder / 'original_npc_paired.csv', index=False)


if __name__ == '__main__':
    for bank in BANKS:
        collect(bank)
