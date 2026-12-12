"""Exercise both effective-weight paths, hook ordering, and the identity substitution on CPU."""
from types import SimpleNamespace

import numpy as np
import torch

from leverage_weights import changed_selector,normalized


class SmallSelector:
    def __init__(self,features,head):
        self.clf_model=SimpleNamespace(head=head)
        self.lSet=np.array([4,2,5])
        self.relevant_indices=np.array([4,2,5,0,6,1,3])
        self.dataset=torch.utils.data.TensorDataset(features)

    def select_samples(self):
        features=self.dataset.tensors[0][self.relevant_indices]
        with torch.no_grad():
            logits=torch.cat([self.clf_model.head.network(x) for x in features.split(2)])
        top=logits.softmax(1).topk(2,dim=1).values
        orig_uncertainties=(1.-(top[:,0]-top[:,1])).reshape(1,-1)
        orig_uncertainties[:,:len(self.lSet)]=0.
        uncertainties = orig_uncertainties
        return uncertainties.numpy().ravel()


def verify():
    torch.manual_seed(20261212)
    x=torch.randn(7,4)
    x[1]=0.
    net=torch.nn.Sequential(torch.nn.Linear(4,256),torch.nn.ReLU(),torch.nn.Linear(256,3))
    head=SimpleNamespace(network=net)
    original=SmallSelector(x,head)
    original_weights=original.select_samples()
    for mode in ("paired_margin","identity_probe","hidden_margin","raw_margin","hidden_only"):
        trace={}
        impl=changed_selector(SmallSelector,mode,trace)
        new=impl(x,head).select_samples()
        if mode in ("paired_margin","identity_probe"):
            np.testing.assert_array_equal(new,original_weights)
            continue
        with torch.no_grad():
            order=original.relevant_indices
            vectors=x[order] if mode=="raw_margin" else net[:2](x[order])
        z=normalized(vectors.numpy())
        prior=np.eye(z.shape[1])+z[:3].T@z[:3]
        expected=np.sum(z*np.linalg.solve(prior,z.T).T,axis=1)
        if mode!="hidden_only":expected*=original_weights
        expected[:3]=0.
        np.testing.assert_allclose(new,expected,atol=1e-6,rtol=2e-5)
        assert len(net[-1]._forward_pre_hooks)==0 and not trace["fallback"]
    print("Small native-margin selector reproduces the manual target weights in all five paths.")


if __name__=="__main__":verify()
