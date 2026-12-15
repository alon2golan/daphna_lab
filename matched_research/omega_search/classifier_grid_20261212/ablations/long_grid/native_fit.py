"""Use the previous 300-epoch, validation-selected MLP with each observed subset."""
from benchmark import *
import tempfile

def run(i,kind):
    import grid
    from native import worker
    from snapshot_io import use_copied_inputs
    from deep_al.vast_noisy.submission20261019 import membership,training
    assert digest(training.__file__)=='ba78150e85fef7a2f6aee8fb1346417328d9af60aad1678a3fd42ca5499a11e0'
    assert digest(membership.__file__)=='5350aef66f211b4a713de3365d5c3f7f86876f4677a61c9ee8fcd765df2076e2'
    bank,case,methods=tasks(i,kind)
    m,eligible=checked(bank)
    image=bank=='imagenet50'
    src=Path(m['source'])
    if image:
        cfg=grid.config()
        val=np.load(grid.INPUT/'validation.npy')
    else:
        use_copied_inputs(worker.evaluate.inputs)
        cfg=worker.a.configuration(epochs=300)
        cfg.merge_from_file(str(src/'inputs/config.yaml'))
        val=np.load(src/'inputs/partitions/validation_indices.npy')
    clean_val=np.load(Path(m['train']).with_name('train_targets.npy'))[val]
    raw=arr(m['train'],m['raw_hash'])
    test=arr(Path(m['view'])/'test_features.npy',m['test_features_sha256'])
    truth=arr(Path(m['view'])/'test_targets.npy',m['test_targets_sha256'])
    assert not np.intersect1d(eligible,val).size
    assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    test_unit=worker.a.unit_features(test)
    classes=50 if image else 100
    for method in methods:
        if method=='random':continue
        dst=ROOT/'mlp'/bank/f'{method}_{case}.csv'
        done={int(r['budget']):r for r in csv.DictReader(dst.open())} if dst.exists() else {}
        for row,local,y in rows(bank,case,method,m,eligible):
            b=row['budget']
            if b in done:
                assert done[b]['membership_key']==row['membership_key']
                continue
            start=time.monotonic()
            indices=eligible[local]
            n=len(indices)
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
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)/'fit'
                model,report=training.fit(xv,classes,group,q,conf,vi,clean_val,test,cfg,out,device='cuda')
                if image:pred=worker.evaluate.logits(model,test_unit).argmax(axis=1)
                else:pred=worker.a.predict(model,test_unit,'cuda',batch_size=cfg.TRAIN.BATCH_SIZE)
                pin=digest(out/'best.pt')
            assert report['epochs']==300 and report['validation_count']==len(val)
            assert not report['training_has_unrevealed_or_test_labels'] and pred.shape==truth.shape
            done[b]=dict(**row,mlp=100*float(np.mean(pred==truth)),model_sha=pin,epoch=report['best_epoch'])
            write(dst,[done[k] for k in sorted(done)])
            print(method,bank,case,b,n,done[b]['mlp'],round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
