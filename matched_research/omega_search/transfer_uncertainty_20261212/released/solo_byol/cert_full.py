"""Direct full 35,000-candidate cold selection with authors' original class on this bank."""
import argparse,hashlib,importlib.util,inspect,json,sys,tempfile,textwrap
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from study import lab


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(device):
    folder=ROOT/'inputs';meta=json.loads((folder/'manifest.json').read_text())
    assert sha(folder/'train.npy')==meta['splits']['train']['sha256']
    assert sha(folder/'test.npy')==meta['splits']['test']['sha256']
    ids=np.load(folder/'eligible_rows.npy');v=np.load(folder/'validation_rows.npy');np.testing.assert_array_equal(np.sort(np.r_[ids,v]),np.arange(50000))
    np.testing.assert_array_equal(np.load(folder/'train_targets.npy'),np.load(lab.P/'cifar100n_expansion_20261129/inputs/clean.npy'))
    np.testing.assert_array_equal(np.load(folder/'observed_cifar100n_0.npy'),np.load(lab.P/'cifar100n_expansion_20261129/inputs/human.npy'))
    raw=np.load(folder/'train.npy',mmap_mode='r')[ids];unit=lab.worker.a.unit_features(raw);ns=lab.binding('byol');base,count=ns['released_selector'](raw)
    if device=='cpu':
        literal=textwrap.dedent(inspect.getsource(base.select_samples));assert literal.count('.cuda(0)')==2
        env={};exec(compile(literal.replace('.cuda(0)','.to(self.device)'),inspect.getfile(base.select_samples), 'exec'),base.select_samples.__globals__,env);fn=env['select_samples']
        original_kernel=base.construct_kernel_fn.__globals__['RBFKernel']
        class CPURelease(base):
            select_samples=fn
            def construct_kernel_fn(self,kernel_name):
                assert kernel_name=='rbf';return original_kernel('cpu')
        cls=CPURelease
    else:cls=base
    datasets=torch.utils.data.TensorDataset(torch.from_numpy(unit),torch.zeros(len(ids),dtype=torch.long));S=ns['Settings'];torch.set_num_threads(8 if device=='cpu' else 2)
    with tempfile.TemporaryDirectory() as td:
        cfg=S(DATASET=S(NAME='CIFAR100'),RNG_SEED=0,ACTIVE_LEARNING=S(UNC_TRANS_FN='identity',SAMPLING_FN='uherding_margin',NORMALIZE=False,ADAPTIVE_DELTA=True,UNC_FEATURE='byol',FEATURE='byol',TEMP=1.),TRAIN=S(BATCH_SIZE=128),NUM_GPUS=1,EXP_DIR=td)
        for key in ('COVERAGE','UNCERTAINTY','INDICES','LOGIT'):cfg[key+'_PATH']=str(Path(td)/(key+'.pkl'))
        nothing=np.empty(0,np.int64);left=np.arange(len(ids));np.random.seed(0)
        obj=cls(cfg,nothing,left,100,1.,ns['Inference'](),dataObj=ns['Pool'](),dataset=datasets,kernel='rbf',permute=True,device=device)
        np.testing.assert_array_equal(obj.uSet,np.random.RandomState(0).permutation(left)[:count(0,100,35000)])
        seq,remain=obj.select_samples();np.testing.assert_array_equal(remain,np.setdiff1d(left,seq))
        assert len(np.unique(seq))==100 and np.isin(seq,obj.uSet).all()
        np.savez_compressed(ROOT/f'cold_{device}_literal.npz',local=seq,rows=ids[seq],candidate=obj.uSet)
        cpu=str(torch.backends.cpu.get_cpu_capability());hardware=torch.cuda.get_device_name(0) if device=='cuda' else cpu
        (ROOT/f'cold_{device}_literal.json').write_text(json.dumps(dict(device=device,hardware=hardware,candidates=len(obj.uSet),seed=0,source=ns['PINNED'],feature_sha256=meta['splits']['train']['sha256'],sampled_hash=hashlib.sha256(obj.uSet.tobytes()).hexdigest(),order_hash=hashlib.sha256(seq.tobytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('device',choices=['cpu','cuda']);main(p.parse_args().device)
