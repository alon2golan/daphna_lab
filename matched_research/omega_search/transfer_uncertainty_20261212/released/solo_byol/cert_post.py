"""Literal source's second clean batch for each of the four fixed omega rules at actual 35k scale."""
import hashlib,importlib.util,inspect,json,pickle,sys,tempfile,textwrap
from pathlib import Path

import numpy as np
import torch
from cert_full import ROOT,lab,sha


def main():
    folder=ROOT/'inputs';snapshot=json.loads((ROOT/'frozen_clean100.json').read_text());assert sha(folder/'clean100_raw_logits.npy')==snapshot['raw_logits_file_sha256']
    loader=importlib.util.spec_from_file_location('frozen_released_weights',ROOT.parent/'weights.py');weights=importlib.util.module_from_spec(loader);loader.loader.exec_module(weights)
    ids=np.load(folder/'eligible_rows.npy');raw=np.load(folder/'train.npy',mmap_mode='r')[ids];hist=np.load(folder/'clean100_rows.npy');left=np.setdiff1d(np.arange(len(raw)),hist)
    with np.load(ROOT/'cold_cpu_literal.npz') as d:np.testing.assert_array_equal(d['local'],hist)
    near=np.load(folder/'neighbors.npy');assert near.shape==(len(raw),13)
    ns=lab.binding('byol');base,count=ns['released_selector'](raw)
    code=textwrap.dedent(inspect.getsource(base.select_samples));assert code.count('.cuda(0)')==2;code=code.replace('.cuda(0)','.to(self.device)')
    def compiled(s):
        env={};exec(compile(s,inspect.getfile(base.select_samples),'exec'),base.select_samples.__globals__,env);return env['select_samples']
    orig=compiled(code);marker='uncertainties = orig_uncertainties\n';assert code.count(marker)==1;modified=compiled(code.replace(marker,'uncertainties = self.target_values\n'))
    rb=base.construct_kernel_fn.__globals__['RBFKernel']
    class ReleaseCPU(base):
        select_samples=orig
        def construct_kernel_fn(self,kernel_name):assert kernel_name=='rbf';return rb('cpu')
    raw_logits=torch.from_numpy(np.load(folder/'clean100_raw_logits.npy'));tau=float(snapshot['temperature']);p=torch.softmax(raw_logits/tau,dim=1).numpy()
    class Frozen(torch.nn.Module):
        def forward(self,rows,unused_label):return {'preds':raw_logits[rows]}
    ds=torch.utils.data.TensorDataset(torch.arange(len(raw)),torch.zeros(len(raw),dtype=torch.long));S=ns['Settings'];torch.set_num_threads(8)
    with tempfile.TemporaryDirectory() as td:
        cfg=S(DATASET=S(NAME='CIFAR100'),RNG_SEED=0,ACTIVE_LEARNING=S(UNC_TRANS_FN='identity',SAMPLING_FN='uherding_margin',NORMALIZE=False,ADAPTIVE_DELTA=True,UNC_FEATURE='byol',FEATURE='byol',TEMP=tau),TRAIN=S(BATCH_SIZE=128),NUM_GPUS=1,EXP_DIR=td)
        for key in ('COVERAGE','UNCERTAINTY','INDICES','LOGIT'):cfg[key+'_PATH']=str(Path(td)/(key+'.pkl'))
        np.random.seed(0);np.random.permutation(len(raw));obj=ReleaseCPU(cfg,hist,left,100,1.,Frozen(),dataObj=ns['Pool'](),dataset=ds,kernel='rbf',permute=True,device='cpu');rel=obj.relevant_indices
        assert hashlib.sha256(obj.uSet.tobytes()).hexdigest()==snapshot['candidate_sha256']
        checks={}
        for arm in ('paired_margin','transfer_tv','neighbor_conf','point_conf'):
            if arm=='paired_margin':q,_=orig(obj)
            else:
                w=weights.weights(p,near,rel,arm);w[:len(hist)]=0;obj.target_values=torch.from_numpy(w[None]);q,_=modified(obj)
            with open(cfg.UNCERTAINTY_PATH,'rb') as f:margin=pickle.load(f)[-1]
            top=torch.topk(torch.from_numpy(p[rel]),2).values;expected=(1-(top[:,0]-top[:,1])).numpy();expected[:len(hist)]=0;np.testing.assert_allclose(margin,expected,rtol=0,atol=2e-6)
            np.savez_compressed(ROOT/f'post200_{arm}.npz',local=q,rows=ids[q],candidate=obj.uSet)
            checks[arm]=dict(queries=len(q),order_hash=hashlib.sha256(q.tobytes()).hexdigest(),max_margin_error=float(np.max(np.abs(margin-expected))))
            (ROOT/'post200_literal.json').write_text(json.dumps(dict(arms=checks,prior=100,candidate_count=len(obj.uSet),bandwidth=float(obj.delta),temperature=tau,backend='literal pinned CPU release with saved exact local native pre-softmax logits'),indent=2)+'\n')
if __name__=='__main__':main()
