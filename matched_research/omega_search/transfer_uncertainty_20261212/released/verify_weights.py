"""Ensure the one pasted selector expression correctly handles neighbors outside the sampled set."""
from types import SimpleNamespace
import numpy as np
import torch

from weights import selector, selfcheck, weights


class Head(torch.nn.Module):
    def forward(self, x, unused):
        return {'preds':x}


class Sample:
    def __init__(self, x, ids, labeled):
        self.lSet=ids[:labeled];self.relevant_indices=ids;self.dataset=torch.utils.data.TensorDataset(x)
        self.cfg=SimpleNamespace(ACTIVE_LEARNING=SimpleNamespace(TEMP=.7));self.device='cpu';self.clf_model=Head()

    def select_samples(self):
        ix=self.relevant_indices
        if len(self.lSet):
            logit_total=self.clf_model(self.dataset.tensors[0][ix],None)['preds']/self.cfg.ACTIVE_LEARNING.TEMP
            p=torch.softmax(logit_total,1);top=torch.topk(p,2,dim=1).values
            orig_uncertainties=(1-(top[:,0]-top[:,1]))[None];orig_uncertainties[:,:len(self.lSet)]=0
        else: orig_uncertainties=torch.ones(1,len(ix))
        uncertainties = orig_uncertainties
        return uncertainties


def main():
    selfcheck()
    rng=np.random.default_rng(81022);x=torch.from_numpy(rng.normal(size=(217,8)).astype(np.float32));ids=rng.permutation(len(x))[:130]
    n=13
    near=np.array([rng.choice(np.delete(np.arange(len(x)),j),n,replace=False) for j in range(len(x))]);p=torch.softmax(x/.7,1).numpy()
    reference=Sample(x,ids,3).select_samples().numpy()[0]
    for method in ('paired_margin','identity_probe','point_conf','neighbor_conf','transfer_tv'):
        tr={};cls=selector(Sample,method,tr,near)
        proposed=cls(x,ids,3).select_samples().numpy()[0]
        if method in ('paired_margin','identity_probe'): np.testing.assert_array_equal(proposed,reference)
        else:
            expected=weights(p,near,ids,method);expected[:3]=0
            np.testing.assert_array_equal(proposed,expected)
            assert tr['additional_posterior_rows']==87 and tr['posterior_rows']==217
        np.testing.assert_array_equal(cls(x,ids,0).select_samples().numpy(),np.ones((1,130)))
    # Exactly certain, alternating predictions force the declared unit fallback.
    x.fill_(-1e6);x[::2,0]=1e6;x[1::2,1]=1e6;tr={}
    calculated=selector(Sample,'transfer_tv',tr,near)(x,ids,3).select_samples().numpy()[0]
    np.testing.assert_array_equal(calculated,np.r_[np.zeros(3),np.ones(len(ids)-3)]);assert tr['fallback']
    print('All posterior weights match independent full-pool calculation, including outside-sample rows, cold start, zero-known targets and unit fallback.')


if __name__=='__main__':main()
