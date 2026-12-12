"""Run the original native 300-epoch MLP on the exact archived retained labels."""
import csv
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
from npc_data import ROOT, P, HUMAN, read, sha, save, cases, cells


def run(bank, case):
    import grid
    from native import worker
    from snapshot_io import use_copied_inputs
    from deep_al.vast_noisy.submission20261019 import membership, training
    assert sha(grid.__file__) == '9f9aadcc4bad3338be8570129f73fcd0f6488072c34f87fd5106ac47040d3be8'
    assert sha(training.__file__) == 'ba78150e85fef7a2f6aee8fb1346417328d9af60aad1678a3fd42ca5499a11e0'
    assert sha(membership.__file__) == '5350aef66f211b4a713de3365d5c3f7f86876f4677a61c9ee8fcd765df2076e2'
    folder=ROOT/bank
    meta=read(folder/'manifest.json')
    src,view=Path(meta['source']), Path(meta['view'])
    assert sha(folder/'retained'/f'{case}.npz') == meta['retained_sha256'][case]
    assert sha(src/'inputs/eligible.npy') == meta['eligible']
    image=bank=='imagenet50'
    if image:
        cfg=grid.config()
        eligible=np.load(grid.INPUT/'eligible.npy')
        val=np.load(grid.INPUT/'validation.npy')
        raw,test=grid.features('train'), grid.features('test')
        clean_val=np.load(grid.BANK/'train_targets.npy')[val]
        noise=grid.INPUT/(case+'.npy')
    else:
        files=read(src/'inputs/provenance.json')['files']
        human=P/'cifar100n_expansion_20261129/inputs'
        np.testing.assert_array_equal(np.load(files['train.labels']),np.load(human/'clean.npy'))
        assert sha(human/'human.npy') == meta['annotation_sha256']['cifar100n'] == HUMAN
        plan=worker.checked_plan(src)
        use_copied_inputs(worker.evaluate.inputs)
        arrays,eligible,cfg=worker.load_data(src,plan)
        raw,test=arrays['train.features'],arrays['test.features']
        val=np.load(src/'inputs/partitions/validation_indices.npy')
        clean_val=np.load(src/'inputs/validation_labels.npy')
        np.testing.assert_array_equal(np.load(files['train.labels'])[val],clean_val)
        noise=Path(read(view/'inputs.json')['annotations'][case]['full'])
    assert not np.intersect1d(eligible,val).size
    assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    assert sha(noise)==meta['annotation_sha256'][case]
    assert sha(view/'test_targets.npy')==meta['targets']
    assert sha(view/'test_features.npy')==meta['test']
    np.testing.assert_array_equal(test,np.load(view/'test_features.npy',mmap_mode='r'))
    observed=np.load(noise)
    test_unit=worker.a.unit_features(test)
    classes=50 if image else 100
    dst=folder/'native'/f'{case}.csv'
    archive=folder/'mlp_predictions'/f'{case}.npz'
    archive.parent.mkdir(exist_ok=True)
    done={int(r['budget']):r for r in csv.DictReader(dst.open())} if dst.exists() else {}
    preds={}
    if archive.exists():
        with np.load(archive) as saved:
            preds={name:saved[name] for name in saved.files}
    print(bank,case,'ready',flush=True)
    for row,local,indices,y in cells(bank,case):
        b=int(row['budget'])
        n=len(indices)
        np.testing.assert_array_equal(eligible[local],indices)
        np.testing.assert_array_equal(observed[indices],y)
        if b in done:
            assert done[b]['membership_key']==row['membership_key'] and f'mlp_{b}' in preds
            continue
        started=time.monotonic()
        if image:
            xv=np.r_[raw[indices],raw[val]]
            vi=np.arange(n,len(xv))
            labeled,others=np.arange(n),vi
        else:
            xv=raw
            vi=val
            labeled,others=indices,eligible[~np.isin(eligible,indices)]
        q=np.full((len(xv),classes),1/classes,dtype=np.float32)
        conf=np.ones(len(xv),dtype=np.float32)
        group=membership.make(q,conf,np.zeros(len(xv),bool),labeled,y,others,'observed_ce')
        np.testing.assert_array_equal(group['indices'],labeled)
        np.testing.assert_array_equal(group['labels'][labeled],y)
        assert not group['soft'].any() and group['hard'].sum()==n and (group['labels'][~group['hard']]==-1).all()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'fit'
            model,report=training.fit(xv,classes,group,q,conf,vi,clean_val,test,cfg,out,device='cuda')
            if image:
                pred=worker.evaluate.logits(model,test_unit).argmax(axis=1)
            else:
                pred=worker.a.predict(model,test_unit,'cuda',batch_size=cfg.TRAIN.BATCH_SIZE)
            model_sha=sha(out/'best.pt')
            if b==100:
                np.testing.assert_array_equal(pred,training.predict_checkpoint(out/'best.pt',test,'cuda'))
        assert report['epochs']==300 and report['validation_count']==len(val)
        assert not report['training_has_unrevealed_or_test_labels']
        truth=np.load(view/'test_targets.npy')
        assert pred.shape==truth.shape
        preds[f'mlp_{b}']=pred.astype(np.int16)
        tmp=archive.with_suffix('.pending.npz')
        np.savez_compressed(tmp,**preds)
        tmp.replace(archive)
        done[b]=dict(**row,mlp=100*float(np.mean(pred==truth)),epochs=report['epochs'],
            best_epoch=report['best_epoch'],optimizer_steps=report['optimizer_steps'],
            validation_count=len(val),model_sha=model_sha,seconds=round(time.monotonic()-started,2))
        save(dst,[done[k] for k in sorted(done)])
        print(bank,case,b,n,done[b]['mlp'],done[b]['seconds'],flush=True)


if __name__=='__main__':
    bank=sys.argv[1]
    run(bank,cases(bank)[int(sys.argv[2])])
