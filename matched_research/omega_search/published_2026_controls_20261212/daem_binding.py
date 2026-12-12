"""Bind immutable released DAEM to a supplied feature bank and classifier."""
import hashlib
import importlib.util
import sys
from types import ModuleType
from unittest.mock import patch
import numpy as np
import torch

PIN='91e18ba524ed5eb7a039cee4d8688e3588750f7b0161150cd547e006bfc1f053'


class Settings(dict):
    __getattr__=dict.__getitem__


class Model(torch.nn.Module):
    def __init__(self,head):
        super().__init__();self.head=head
    def forward(self,x):
        return {'preds':self.head(x)}


class Loader:
    def getSequentialDataLoader(self,indexes,batch_size,data):
        return torch.utils.data.DataLoader(torch.utils.data.Subset(data,np.asarray(indexes,int)),batch_size=batch_size,shuffle=False,num_workers=0)


def load(source,raw,name):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==PIN
    utils=ModuleType('pycls.datasets.utils');ds=ModuleType('pycls.datasets');pkg=ModuleType('pycls')
    # Keep positional dataset name and keyword image dataset separate, as in the authors' loader.
    def get(name_arg,seed_arg,*,train,is_diffusion,feature_type,dataset):
        assert (name_arg,seed_arg,train,is_diffusion,feature_type,len(dataset))==(name,0,True,False,'frozen',len(raw))
        return raw.copy()
    pkg.datasets=ds;ds.utils=utils;utils.load_features=get
    spec=importlib.util.spec_from_file_location('pinned_authors_daem',source)
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'pycls':pkg,'pycls.datasets':ds,'pycls.datasets.utils':utils}):spec.loader.exec_module(module)
    return module.UMMD


def execute(cls,name,unit,labeled,remaining,head,device,np_rng,torch_state,count=100):
    cfg=Settings(DATASET=Settings(NAME=name),RNG_SEED=0,ACTIVE_LEARNING=Settings(SAMPLING_FN='wmmd_margin',UNC_FEATURE='frozen',TEMP=1.))
    ds=torch.utils.data.TensorDataset(torch.from_numpy(unit),torch.zeros(len(unit),dtype=torch.long))
    selector=cls(cfg,np.asarray(labeled,int),np.asarray(remaining,int),count,1.,Model(head),dataObj=Loader(),dataset=ds,device=device)
    old_np=np.random.get_state();old_torch=torch.get_rng_state()
    try:
        np.random.set_state(np_rng.get_state());torch.set_rng_state(torch_state)
        pick,rest=selector.select_samples()
        np_rng.set_state(np.random.get_state());next_torch=torch.get_rng_state()
    finally:
        np.random.set_state(old_np);torch.set_rng_state(old_torch)
    assert len(np.unique(pick))==len(pick)==count and np.isin(pick,remaining).all()
    np.testing.assert_array_equal(rest,np.setdiff1d(remaining,pick))
    return pick,rest,next_torch,float(selector.delta)


def initial(global_rows,n_global):
    rng=np.random.RandomState(0);perm=rng.permutation(n_global)
    by_global=np.full(n_global,-1,int);by_global[global_rows]=np.arange(len(global_rows))
    mapped=by_global[perm];base=mapped[mapped>=0]
    assert len(np.unique(base))==len(global_rows)
    return base,rng,torch.Generator().manual_seed(0).get_state()
