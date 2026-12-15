"""Restart the released NPC at the saved AUM decision. Keep the same 100-label rounds."""
from common import *
import sys,os
import run_official as ref

def run(i):
    b,c=TASKS[i]
    m,el=checked(b)
    src=P/'classifier_grid_20261212/npc'/b
    meta=read(src/'manifest.json')
    view=Path(m['view'])
    cli=meta['source_cli'][c].copy()
    assert cli[cli.index('--noise_mom_coeff')+1]=='0' and cli[cli.index('--al')+1]=='npc'
    assert int(cli[cli.index('--budget')+1])==100 and '--use_linear_model' in cli
    old=Path(cli[1]).parent
    out=ROOT/'private'/b/c
    out.mkdir(parents=True,exist_ok=True)
    img=b=='imagenet50'
    start=1500 if img and c=='asym50' else 2000
    f=old/'fits'/f'{start:05d}'
    prev=read(f/'baseline_result.json')
    srcdata=arr(f/'fit_inputs.npz',prev['fit_inputs_sha256'])
    prior,mask,score=[srcdata[x] for x in ['acquired_indices','base_keep','aum_scores']]
    assert len(prior)==start and mask.dtype==bool and mask.sum()==prev['kept']
    y=arr(*m['annotations'][c])[el]
    np.testing.assert_array_equal(y[prior],srcdata['observed_labels'])
    with arr(src/'retained'/f'{c}.npz',meta['retained_sha256'][c]) as index:
        np.testing.assert_array_equal(prior[mask],index['local_'+str(start)])
    assert digest(view/'train_features.npy')==meta['features']
    np.testing.assert_array_equal(np.load(view/'train_targets.npy'),np.load(Path(m['train']).with_name('train_targets.npy'))[el])
    up=P/'cifar_matched_npc_20261127'/('active_learning_with_label_noise-'+ref.UPSTREAM_COMMIT)
    official,paths,_,yaml=ref.load_upstream(up)
    torch=official.torch
    state=torch.load(f/'fit_state.pt',map_location='cpu',weights_only=True)
    conf=yaml.safe_load(Path(cli[1]).read_text())
    conf['OUT_DIR']=str(out)
    cli[1]=str(out/'resume.yaml')
    Path(cli[1]).write_text(yaml.safe_dump(conf))
    cli[cli.index('--num_episodes')+1]=str((10000-start)//100+1)
    # Bootstrap the first loader from the last archived mask and RNG. The
    # following 80 rounds use the original sampling, AUM and fit routines.
    for s in ['train','test']:paths[s]['IMAGENET50' if img else 'CIFAR100']['byol']=str(view/f'{s}_features.npy')
    class Fixed(ref.FeatureDataset):
        def __init__(self,train):
            self.train=train
            split='train' if train else 'test'
            self.features=np.load(view/f'{split}_features.npy')
            self.targets=np.load(view/f'{split}_targets.npy')
            self.only_features=True
            self.classes=list(range(50 if img else 100))
            if train:
                self.noisy_labels=y
                self.is_noisy=y!=self.targets
                self.noise_rate=float(cli[cli.index('--noise_rate')+1])
    class Data(official.Data):
        def getDataset(self,save_dir,isTrain=True,isDownload=True,only_features=False,representation_model=None,exp_dir=None,project_features=False):
            assert only_features and not project_features
            a=Fixed(isTrain)
            return a,len(a)
    official.Data=Data
    sample=official.ActiveLearning.sample_from_uSet
    noise=official.LearningWithNoisyLabels.identify_noisy_samples
    loader=Data.getIndexesDataLoader
    trainer=official.train_model
    tester=official.test_model
    last=prior
    def resume(self,model,lSet,uSet,*args,**kwargs):
        if not len(lSet):
            return prior.copy(),np.setdiff1d(uSet,prior)
        return sample(self,model,lSet,uSet,*args,**kwargs)
    def aum(self,l_set,u_set,return_scores=False,silent=False):
        nonlocal last
        if len(l_set)==start and return_scores:
            np.testing.assert_array_equal(l_set,prior)
            assert self.cfg.NOISE.MOMENTUM_COEFFICIENT==0
            self.noise_records=dict(zip(prior,2*mask.astype(int)-1))
            self.num_predictions=dict.fromkeys(prior,1)
            return mask.copy(),score.copy(),None,None,None
        result=noise(self,l_set,u_set,return_scores=return_scores,silent=silent)
        if return_scores:
            count=len(l_set)
            np.testing.assert_array_equal(l_set[:-100],last)
            assert len(np.unique(l_set))==count
            last=l_set.copy()
            keep=result[0]
            if not np.any(keep):
                (out/'empty.json').write_text(json.dumps(dict(budget=count)))
                raise RuntimeError(f'Official AUM retained no samples at budget {count}')
            if count in ENDPOINTS:
                save(history(b,f'npc_{c}_{count}'),ids=l_set[keep],acquired=l_set,mask=keep)
        return result
    def restore(self,indexes,batch_size,data):
        np.testing.assert_array_equal(indexes,prior[mask])
        Data.getIndexesDataLoader=loader
        ref.restore_rng(torch,state['rng'])
        return loader(self,indexes,batch_size,data)
    def fit(dl,model,opt,cfg,train_set):
        assert not cfg.ACTIVE_LEARNING.FINE_TUNE and cfg.OPTIM.MAX_EPOCH==500
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        official.train_model=trainer
        return trainer(dl,model,opt,cfg,train_set)
    def audit(dl,cfg,episode,model,checkpoint_file=None):
        accuracy,sha=ref.evaluate(tester,dl,cfg,episode,model,checkpoint_file)
        row=dict(accuracy=accuracy,archived=prev['accuracy'],same_predictions=sha==prev['prediction_sha256'],start=start)
        (out/'replay.json').write_text(json.dumps(row))
        print('Restart audit',row,flush=True)
        official.test_model=tester
        return accuracy
    official.ActiveLearning.sample_from_uSet=resume
    official.LearningWithNoisyLabels.identify_noisy_samples=aum
    Data.getIndexesDataLoader=restore
    official.train_model=fit
    official.test_model=audit
    ref.official_cli(official,cli)
    assert len(last)==10000
    (out/'done.json').write_text(json.dumps(dict(budget=len(last))))
if __name__=='__main__':
    try:run(int(sys.argv[1]))
    except RuntimeError as e:
        if not str(e).startswith('Official AUM retained no samples at budget '):raise
        # The classifier is undefined at this and later budgets. Preserve
        # previous measurements so the paired evaluators can still use them.
        print('History ends:',e,flush=True)
