import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from extension import check, readouts

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent/'prototype_prior_diffusion_20261212'
POST = ROOT.parent/'posterior_label_cs_20261212'
sys.path[:0] = [str(POST), str(PRIOR)]
import run as replay
from prior import extend, prototype_probabilities
from posterior import predict


@torch.inference_mode()
def study(bank, cases_to_run):
    check()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if bank == 'fresh_simclr':
        from study import CACHE, measure
        source = CACHE/'global_test.npy'
        assert measure.digest(source) == json.loads((PRIOR/'inputs.json').read_text())['cache_files'][source.name]
        test = np.load(source, mmap_mode='r')
        data = replay.fresh_data()
    else:
        import original
        data = replay.original_data(bank)
        test = original.bank_geometry(bank)[0]['global'][1]
    train, truth, rows, order, cases, col, sym, near, weight, controls, field, fn, identity, device = data
    assert len(rows) == len(train) and len(order) == len(np.unique(order)) == 1400
    assert set(cases) == set(replay.CASES[:-1] if bank == 'imagenet50' else replay.CASES)
    assert near.shape == weight.shape == (len(truth), 50)
    torch.testing.assert_close(weight.sum(1), torch.ones(len(truth), device=weight.device), atol=2e-6, rtol=0)
    folder = ROOT/bank
    folder.mkdir(exist_ok=True)
    for case in cases_to_run:
        if case not in cases:
            continue
        target = folder/(case+'.csv')
        records = list(csv.DictReader(target.open())) if target.is_file() else []
        done = {int(record['budget']) for record in records}
        draw, annotation, obs = cases[case]
        for budget in replay.CHECK:
            if budget in done:
                continue
            ids = order[:budget]
            current = obs[ids]
            classes, inverse, counts = np.unique(current, return_inverse=True, return_counts=True)
            key = identity(rows[ids], current)
            ref = controls[case,budget]
            assert ref['membership_key'] == key and ref['annotation_sha256'] == annotation
            base, query, _ = prototype_probabilities(train, test[:len(truth)], ids, counts, inverse)
            field_scores = predict(fn, base, ids, inverse, col, sym, device).to(device)
            score = readouts(field_scores, base.to(device), query.to(device), near, weight)
            torch.testing.assert_close(score['zero'], extend(field_scores,near,weight), rtol=1e-6, atol=1e-7)
            def accuracy(predictions):
                return 100*np.mean(classes[predictions.argmax(1).cpu().numpy()] == truth)
            row = dict(bank=bank, condition=case, draw=draw, seed=0, budget=budget,
                       annotation_sha256=annotation, membership_key=key, test_count=len(truth), direct=accuracy(query))
            row.update({name: accuracy(score[name]) for name in ('zero','half','one','fitted')})
            row['slope_mean'] = score['slope'].mean().item()
            row['archived_reference'] = float(ref[field])
            np.testing.assert_allclose(row['zero'], row['archived_reference'], atol=100/len(truth)+1e-6, rtol=0)
            records.append(row)
            replay.checkpoint(target, records)
            print(bank,case,budget,round(row['fitted']-row['zero'],2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bank', choices=['fresh_simclr','byol','simclr','imagenet50'])
    parser.add_argument('cases', nargs='+', choices=replay.CASES)
    args = parser.parse_args()
    study(args.bank,args.cases)
