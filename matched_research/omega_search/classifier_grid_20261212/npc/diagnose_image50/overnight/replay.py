"""Run the released selector and linear fit. Compact outputs go to a new folder."""
import sys
import tempfile
import json
import numpy as np
from pathlib import Path
from common import P,checked,read,digest,arr,key,save
from plan import TASKS,HERE,BUDGETS,ARMS,settings
import run_official as ref


class NoLabels(Exception):
    pass


def run(index,check_only=False):
    arm,case=TASKS[index]
    filt,radius,drop,pct=ARMS[arm]
    folder=HERE/'runs'/arm/case
    if (folder/'status.json').is_file():
        print('Already finished',arm,case)
        return
    m,el=checked('imagenet50')
    view=Path(m['view'])
    teacher=P/'classifier_grid_20261212/npc/imagenet50'
    meta=read(teacher/'manifest.json')
    orig=meta['source_cli'][case]
    assert read(Path(orig[1]).parent/'config_record.json')['cli']==orig
    assert meta['annotation_sha256'][case]==m['annotations'][case][1]
    observed=arr(*m['annotations'][case])[el]
    assert digest(view/'train_features.npy')==meta['features']==m['feature_sha256']
    np.testing.assert_array_equal(np.load(view/'train_targets.npy'),arr(*m['annotations']['clean'])[el])
    assert digest(view/'test_targets.npy')==m['test_targets_sha256']
    assert digest(view/'test_features.npy')==m['test_features_sha256']
    up=P/'cifar_matched_npc_20261127'/('active_learning_with_label_noise-'+ref.UPSTREAM_COMMIT)
    if check_only:
        import yaml
        from sklearn.linear_model import LogisticRegression
        assert digest(up/'deep-al/pycls/lnl/CrossValidation.py')=='3ab1f0aa32d8dacf3dc0d9d841e97ad929645811a2f09f9355295706f9be8122'
        cfg=yaml.safe_load(Path(orig[1]).read_text())
        assert cfg['MODEL']['NUM_CLASSES']==50
        print(arm,case,len(el),settings(orig,arm,'dry.yaml'),pct,flush=True)
        return
    official,paths,_,yaml=ref.load_upstream(up)
    conf=yaml.safe_load(Path(orig[1]).read_text())
    assert conf['MODEL']['NUM_CLASSES']==50 and conf['TRAIN']['BATCH_SIZE']==50
    assert conf['OPTIM']['BASE_LR']==.01 and conf['DATASET']['REPRESENTATION_MODEL']=='byol'
    for s in ('train','test'):
        paths[s]['IMAGENET50']['byol']=str(view/f'{s}_features.npy')
    class ImageFeatures(ref.FeatureDataset):
        def __init__(self,train):
            self.train=train
            split='train' if train else 'test'
            self.features=np.load(view/f'{split}_features.npy')
            self.targets=np.load(view/f'{split}_targets.npy')
            self.only_features=True
            self.classes=list(range(50))
            if train:
                self.noisy_labels=observed
                self.is_noisy=observed!=self.targets
                self.noise_rate=float(orig[orig.index('--noise_rate')+1])

    class Data(official.Data):
        def getDataset(self,save_dir,isTrain=True,isDownload=False,only_features=False,
                       representation_model='byol',exp_dir=None,project_features=False):
            assert only_features and representation_model=='byol' and not project_features
            obj=ImageFeatures(isTrain)
            return obj,len(obj)

    official.Data=Data
    if pct!=80:
        from pycls.lnl.AUM import AUM
        original=AUM.__init__
        def change_percentile(self,*args,**kwargs):
            assert len(args)==4 and 'thr_percentile' not in kwargs
            original(self,*args,thr_percentile=pct,**kwargs)
            assert self.epochs==40 and self.thr_percentile==pct
        AUM.__init__=change_percentile
    stock_filter=official.LearningWithNoisyLabels.identify_noisy_samples
    stock_loader=Data.getIndexesDataLoader
    stock_test=official.test_model
    prior=np.empty(0,np.int64)
    pending=None
    tested=[]
    folder.mkdir(parents=True,exist_ok=True)
    def capture(self,l_set,u_set,return_scores=False,silent=False):
        nonlocal prior,pending
        result=stock_filter(self,l_set,u_set,return_scores=return_scores,silent=silent)
        if return_scores:
            n=len(l_set)
            assert self.cfg.ACTIVE_LEARNING.NOISE_DROPOUT==drop
            assert self.cfg.OPTIM.MAX_EPOCH==500 and self.cfg.RNG_SEED==0
            assert n==len(prior)+100 and len(np.unique(l_set))==n
            np.testing.assert_array_equal(l_set[:-100],prior)
            prior=l_set.copy()
            keep=np.asarray(result[0],dtype=bool)
            np.testing.assert_array_equal(self.train_data.noisy_labels[l_set],observed[l_set])
            if n in BUDGETS or not keep.any():
                save(folder/f'{n:05d}.npz',acquired=prior,mask=keep,ids=prior[keep],
                     scores=np.asarray(result[1]),observed=observed[l_set])
            if not keep.any():
                raise NoLabels(n)
            pending=prior[keep]
        return result
    def verify_loader(self,indexes,batch_size,data):
        if pending is not None:
            np.testing.assert_array_equal(indexes,pending)
        return stock_loader(self,indexes,batch_size,data)
    def test(dl,cfg,episode,model,checkpoint_file=None):
        nonlocal pending
        if pending is None:
            return stock_test(dl,cfg,episode,model,checkpoint_file)
        n=len(prior)
        if n in BUDGETS:
            acc,pin=ref.evaluate(stock_test,dl,cfg,episode,model,checkpoint_file)
            result=dict(arm=arm,case=case,budget=n,kept=len(pending),linear=acc,
                        classes=int(len(np.unique(observed[pending]))),prediction_sha256=pin,
                        annotations=m['annotations'][case][1],membership=key(el[pending],observed[pending]))
            ref.write_json(folder/f'{n:05d}.json',result)
            print('Measured',arm,case,n,len(pending),flush=True)
            tested.append(n)
        else:
            acc=stock_test(dl,cfg,episode,model,checkpoint_file)
        pending=None
        return acc
    official.LearningWithNoisyLabels.identify_noisy_samples=capture
    Data.getIndexesDataLoader=verify_loader
    official.test_model=test
    with tempfile.TemporaryDirectory(prefix='npc-checkpoints-') as tmp:
        conf['OUT_DIR']=tmp
        cfg_path=Path(tmp)/'byol.yaml'
        cfg_path.write_text(yaml.safe_dump(conf))
        cli=settings(orig,arm,cfg_path)
        ref.write_json(folder/'settings.json',dict(arm=arm,case=case,commit=ref.UPSTREAM_COMMIT,
                     seed=0,cli=cli,percentile=pct if filt=='aum' else None,eligible=m['eligible_sha256'],
                     features=m['feature_sha256'],annotations=m['annotations'][case][1]))
        stop=None
        try:
            ref.official_cli(official,cli)
        except NoLabels as error:
            stop=int(error.args[0])
        assert tested==[n for n in BUDGETS if stop is None or n<stop]
        ref.write_json(folder/'status.json',dict(complete=tested,empty=stop))
        print('Finished',arm,case,len(tested),stop,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),'--check' in sys.argv)
