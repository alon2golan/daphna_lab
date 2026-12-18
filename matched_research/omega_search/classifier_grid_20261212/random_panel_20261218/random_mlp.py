"""Same native 300-epoch fit and ImageNet50 inference as long_grid/native_fit.py."""
from pathlib import Path
import tempfile
import numpy as np
from common import arr, digest
from inputs import a, config, membership, training


def classifier(m,bank,eligible,val,truth):
    image = bank=='imagenet50'
    config(bank)
    if image:
        from native import worker
        cfg=a.configuration(epochs=300,seed=0,workers=0)
        cfg.defrost()
        cfg.MODEL.NUM_CLASSES=50
        cfg.MODEL.FEATURE_DIM=2048
    else:
        cfg=a.configuration(epochs=300)
        cfg.merge_from_file(str(Path(m['source'])/'inputs/config.yaml'))
    assert cfg.OPTIM.MAX_EPOCH==300 and cfg.RNG_SEED==0
    raw=arr(m['train'],m['raw_hash'])
    clean_val=arr(*m['annotations']['clean'])[val]
    test=arr(Path(m['view'])/'test_features.npy',m['test_features_sha256'])
    test_unit=a.unit_features(test)
    classes=50 if image else 100

    def train(rows,y):
        if image:
            xv=np.r_[raw[rows],raw[val]]
            vi=np.arange(len(y),len(xv))
            labeled,others=np.arange(len(y)),vi
        else:
            xv,vi=raw,val
            labeled,others=rows,eligible[~np.isin(eligible,rows)]
        q=np.full((len(xv),classes),1/classes,dtype=np.float32)
        w=np.ones(len(xv),dtype=np.float32)
        group=membership.make(q,w,np.zeros(len(xv),bool),labeled,y,others,'observed_ce')
        np.testing.assert_array_equal(group['indices'],labeled)
        np.testing.assert_array_equal(group['labels'][labeled],y)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'fit'
            model,report=training.fit(xv,classes,group,q,w,vi,clean_val,test,cfg,out,device='cuda')
            pred=(worker.evaluate.logits(model,test_unit).argmax(axis=1) if image else
                  a.predict(model,test_unit,'cuda',batch_size=cfg.TRAIN.BATCH_SIZE))
            assert report['epochs']==300 and report['validation_count']==len(val)
            assert not report['training_has_unrevealed_or_test_labels'] and pred.shape==truth.shape
            return dict(correct=int((pred==truth).sum()),epochs=300,epoch=int(report['best_epoch']),
                        model_sha=digest(out/'best.pt'))
    return train
