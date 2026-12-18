"""Complete the 36 standard budgets, keeping the two existing BYOL histories intact."""
from pathlib import Path
import sys
import numpy as np
from common import P, checked, arr, key, read, OLD, TASKS
from cells import BUDGETS

ROOT = Path(__file__).resolve().parent
SPECIAL = {('byol', 'clean'), ('byol', 'cifar100n')}
PAIRS = [('imagenet50','clean'), ('simclr','clean'), ('simclr','cifar100n')]
PAIRS += [p for p in TASKS if p not in SPECIAL and p not in PAIRS]
assert len(set(PAIRS)) == len(PAIRS) == 27
NOISY = [p for p in PAIRS if p[0]=='byol']
SCHEDULE = [100,500,1000,2000,5000,10000] + [n for n in BUDGETS if n not in (100,500,1000,2000,5000,10000)]


def prefix(m, el, bank, case, order, n, ann):
    ids = order[:n]
    rows = el[ids]
    y = ann[rows]
    assert len(np.unique(rows)) == n
    meta = dict(bank=bank, method='random', condition=case, budget=n, seed=0, draw=0,
                fitted_count=n, test_count=m['test_count'], membership_key=key(rows,y),
                annotation_sha256=m['annotations'][case][1], classes_seen=len(np.unique(y)))
    return meta, ids, rows, y


def job(kind, idx):
    import torch
    from inputs import write_json
    torch.set_num_threads(1)
    if kind=='panel':
        bank, case = PAIRS[idx]
        ns = BUDGETS
    elif kind=='supervised':
        bank, case = NOISY[idx % len(NOISY)]
        ns = [SCHEDULE[idx // len(NOISY)]]
    else:
        bank, case = PAIRS[idx % len(PAIRS)]
        ns = SCHEDULE[idx // len(PAIRS)::6]
    out = ROOT/'scores'/kind/bank
    m, el = checked(bank)
    ann = arr(*m['annotations'][case])
    order = np.random.default_rng(0).permutation(len(el))[:10000]
    audit = arr(OLD/(bank+'.npz'),m['input_hash'])
    np.testing.assert_array_equal(order[:2000],audit['orders'][0])
    view = Path(m['view'])
    val = np.load(Path(m['source'])/'inputs'/('validation.npy' if bank=='imagenet50' else 'partitions/validation_indices.npy'))
    np.testing.assert_array_equal(np.sort(np.r_[el,val]),np.arange(len(ann)))
    truth = arr(view/'test_targets.npy',m['test_targets_sha256'])
    assert len(truth)==m['test_count']
    print(kind,bank,case,ns,flush=True)
    if kind=='panel':
        import transfer
        from benchmark import write
        ops = transfer.original(False)
        x = ops['unit'](arr(view/'train_features.npy',m['feature_sha256']))
        q = ops['unit'](arr(view/'test_features.npy',m['test_features_sha256']))
        folder = Path(read(P/'classifier_grid_20261212/npc'/bank/'geometry.json')['origin'])
        info = read(folder/'manifest.json')
        assert info['neighbor_hash']==m['neighbor_hash']
        maps = {k: [arr(folder/f,info['files'][f]) for f in (k+'_train.npy',k+'_test.npy')]
                for k in ('local','global')}
        sims = q @ x[order].T
        results = []
    elif kind=='itai':
        import run_cells
        study = run_cells.Study(bank)
        np.testing.assert_array_equal(study.el,el)
        np.testing.assert_array_equal(study.targets[case],ann)
        run_cells.output = lambda cell: out/f'{cell[1]}_{cell[3]}.json'
    elif kind=='mlp':
        from random_mlp import classifier
        train = classifier(m,bank,el,val,truth)
    elif kind=='supervised':
        from supervised import fit
        assert m['eligible_sha256']==checked('simclr')[0]['eligible_sha256']
        clean = arr(*m['annotations']['clean'])
    else:
        raise ValueError(kind)
    for n in ns:
        dst=out/f'{case}_{n}.json'
        if dst.is_file():continue
        meta,ids,rows,y=prefix(m,el,bank,case,order,n,ann)
        if kind=='panel':
            pred = {k:ops['predict'](a,b[:len(truth)],ids,y) for k,(a,b) in maps.items()}
            pred['one_nn']=y[sims[:,:n].argmax(1)]
            results.append(dict(**meta,**{k:100*float((v==truth).mean()) for k,v in pred.items()}))
        elif kind=='itai':
            study.run((bank,case,'random',n),(rows,y,meta['membership_key']))
        else:
            result=train(rows,y) if kind=='mlp' else fit(rows,y,val,clean,truth)
            write_json(dst,dict(**meta,**result,**{kind:100*result['correct']/len(truth)}))
        print('done',kind,bank,case,n,flush=True)
    if kind=='panel':write(out/(case+'.csv'),results)


if __name__=='__main__':
    job(sys.argv[1],int(sys.argv[2]))
