"""Paired CPU check using the pinned lab's unchanged 300-epoch training loop."""
from pathlib import Path
import argparse
import os
import sys
import tempfile
import time
import numpy as np
import pandas as pd
import torch
from pilot import HERE, validated, metadata, local, CASE, digest, membership
SOURCE = Path(os.environ.get('COV_HEAD', '/private/tmp/cov-weight-head-20261215'))
sys.path[:0] = [str(HERE.parents[2]), str(SOURCE)]
from vast_noisy.submission20261019 import training, adapters, membership as group

assert digest(Path(training.__file__)) == 'ba78150e85fef7a2f6aee8fb1346417328d9af60aad1678a3fd42ca5499a11e0'
assert digest(Path(group.__file__)) == '5350aef66f211b4a713de3365d5c3f7f86876f4677a61c9ee8fcd765df2076e2'


def run(bank, cases, methods, budgets, external=None):
    if bank!='imagenet50':
        assert "cifar100n" in cases
    if bank in ('barlow','moco'):
        from transfer_votes import load, ROOT
        x,_,truth,eligible,annotations,_=load(bank)
        meta=metadata('byol')
        raw=np.load(ROOT/bank/'train.npy',mmap_mode='r')
        test=np.load(ROOT/bank/'test.npy',mmap_mode='r')
    else:
        x, _, _, eligible, annotations, test, truth = validated(bank)
        meta = metadata(bank)
        raw = np.load(local(CASE[bank][1]),mmap_mode='r')
    if bank=='imagenet50':
        val = np.load(SOURCE/'imagenet50_covsplit_20261208/inputs/validation.npy')
    else:
        val = np.load(local(Path(meta['source'])/'inputs/partitions/validation_indices.npy'))
    np.testing.assert_array_equal(np.sort(val), np.setdiff1d(np.arange(len(raw)),eligible))
    clean = np.load(local(Path(meta['annotations']['clean'][0])))
    classes = 50 if bank=='imagenet50' else 100
    cfg = adapters.configuration(epochs=300, seed=0, workers=0)
    cfg.defrost()
    cfg.MODEL.NUM_CLASSES = classes
    cfg.MODEL.FEATURE_DIM = x.shape[1]
    assert cfg.TRAIN.BATCH_SIZE==100 and cfg.TRAIN.EVAL_PERIOD==2
    for c in cases:
        if bank=='imagenet50' and c=='cifar100n':
            continue
        for b in budgets:
            for method in (['unit',*methods] if external is None else methods):
                record = HERE/bank/('cpu' if external is None else 'human_cpu')/f'{c}_{method}.csv'
                record.parent.mkdir(parents=True,exist_ok=True)
                old = pd.read_csv(record) if record.exists() else None
                if external is None:
                    path = HERE/bank/'orders'/c/f'{method}.npz'
                    with np.load(path) as h:
                        ids, rows, known = (h[k][:b] for k in ('local','rows','known'))
                else:
                    ids=external(bank,c,method,b,eligible,annotations[c])
                    rows,known=eligible[ids],annotations[c][ids]
                assert len(ids)==len(np.unique(ids)) and 0<len(ids)<=b
                np.testing.assert_array_equal(rows,eligible[ids])
                np.testing.assert_array_equal(known,annotations[c][ids])
                key = membership(rows,known)
                if old is not None and b in old.budget.values:
                    assert old[old.budget==b].membership_key.item()==key
                    continue
                start = time.monotonic()
                if bank=='imagenet50':
                    features = np.r_[raw[rows],raw[val]]
                    vi = np.arange(b,len(features))
                    labeled, other = np.arange(b), vi
                else:
                    features = raw
                    vi = val
                    labeled, other = rows, eligible[~np.isin(eligible, rows)]
                q = np.full((len(features),classes),1/classes,dtype=np.float32)
                conf = np.ones(len(q),dtype=np.float32)
                mask = group.make(q,conf,np.zeros(len(q),bool),labeled,known,other,'observed_ce')
                assert not mask['soft'].any() and mask['hard'].sum()==len(ids)
                with tempfile.TemporaryDirectory() as tmp:
                    model,report = training.fit(features,classes,mask,q,conf,vi,clean[val],
                                                test,cfg,Path(tmp)/'fit',device='cpu')
                    pred=adapters.predict(model,adapters.unit_features(test),'cpu',batch_size=100)
                assert report['epochs']==300 and not report['training_has_unrevealed_or_test_labels']
                score=100*np.mean(pred==truth)
                row = dict(bank=bank,condition=c,method=method,budget=b,seed=0,membership_key=key,
                           annotation_sha256=meta['annotations'][c][1],cpu_mlp=score)
                pd.concat([old,pd.DataFrame([row])],ignore_index=True).to_csv(record,index=False)
                print(bank,c,method,b,round(score,3),round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('bank')
    parser.add_argument('--cases',nargs='+',default=['sym40','cifar100n','sym20','sym30','sym50','clean'])
    parser.add_argument('--methods',nargs='+',default=['pc_local_gap','pc_votes'])
    parser.add_argument('--budgets',nargs='+',type=int,default=[400,800,1400])
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.bank,args.cases,args.methods,args.budgets)
