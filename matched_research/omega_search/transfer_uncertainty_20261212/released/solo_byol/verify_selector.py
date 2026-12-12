"""Literal 100-pick published CPU reference against the accelerated greedy expression."""
import ast,contextlib,io,json,time,textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from fast import select_dense,select_sparse,positive,rbf
from geometry import AUTHORS,CACHE,ROOT,file_sha,sha


def literal(K,hist,can,logits,weight=None):
    path=AUTHORS/'uherding.py';assert file_sha(path)=='ea6bdb585893bea7f88b79a87af8a8a066145a82156cb8a6fa62dec1bdb03d0c'
    src=path.read_text();cls=next(n for n in ast.parse(src).body if getattr(n,'name','')=='UHerding');f=next(n for n in cls.body if getattr(n,'name','')=='select_samples');fn=textwrap.dedent(ast.get_source_segment(src,f))
    assert fn.count('.cuda(0)')==2;fn=fn.replace('.cuda(0)','.to(self.device)')
    if weight is not None:
        marker='uncertainties = orig_uncertainties\n';assert fn.count(marker)==1;fn=fn.replace(marker,'uncertainties = self.fixed_weights\n')
    ns=dict(torch=torch,np=np,tqdm=lambda it,**_:it,time=time)
    exec(compile(fn,str(path),'exec'),ns)
    class Head(torch.nn.Module):
        def forward(self,x,y):return {'preds':x}
    class Pool:
        def getSequentialDataLoader(self,indexes,batch_size,data):return torch.utils.data.DataLoader(torch.utils.data.Subset(data,indexes),batch_size=128)
    ids=np.r_[hist,can];ds=torch.utils.data.TensorDataset(torch.from_numpy(logits),torch.zeros(len(logits),dtype=torch.long))
    obj=SimpleNamespace(device='cpu',clf_model=Head(),dataObj=Pool(),relevant_indices=ids,dataset=ds,lSet=hist,
        cfg=SimpleNamespace(ACTIVE_LEARNING=SimpleNamespace(TEMP=.7)),unc_measure='margin',save_results=lambda *a:None,
        uncertainty_path=None,indices_path=None,logit_path=None,kernel_all=torch.from_numpy(K),kernel_la=torch.from_numpy(K[:len(hist)]),
        budgetSize=100,total_uSet=can)
    if weight is not None:
        values=weight[ids].copy();values[:len(hist)]=0;obj.fixed_weights=torch.from_numpy(values)[None]
    with contextlib.redirect_stdout(io.StringIO()):got,_=ns['select_samples'](obj)
    return got


def main():
    import sys,importlib.util
    p=ROOT.parent/'weights.py';spec=importlib.util.spec_from_file_location('transfer_formula',p);w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
    torch.set_num_threads(2);rng=np.random.default_rng(2026121251);n=992;ix=rng.permutation(45000)[:n]
    d=np.load(CACHE/'distances.npy',mmap_mode='r')[np.ix_(ix,ix)];logits=rng.normal(size=(n,100)).astype(np.float32)
    p=torch.softmax(torch.from_numpy(logits)/.7,1);top=p.topk(2).values;p=p.numpy();margin=(1-(top[:,0]-top[:,1])).numpy();inds=np.arange(n)
    seeded=rng.permutation(n);K=rbf(d[np.ix_(seeded,seeded)],1.);empty=np.empty(0,int)
    cold=literal(K,empty,seeded,logits);fast=seeded[select_dense(K,0,np.ones(n,np.float32))];np.testing.assert_array_equal(cold,fast)
    can=rng.permutation(np.setdiff1d(inds,cold));rel=np.r_[cold,can];block=d[np.ix_(cold,cold)];h=block[np.tril(block,-1)>0].min();K=rbf(d[np.ix_(rel,rel)],h);edge=positive(d,cold)
    near=np.argsort(d+2*np.eye(n),axis=1,kind='stable')[:,:13];checks={}
    for name in ('paired_margin','point_conf','neighbor_conf','transfer_tv'):
        v=margin if name=='paired_margin' else w.weights(p,near,inds,name);want=literal(K,cold,can,logits,None if name=='paired_margin' else v)
        got,evals=select_sparse(edge,d,cold,can,h,v);np.testing.assert_array_equal(want,got);checks[name]=dict(equal_ordered_queries=100,exact_recalculations=evals,sha=sha(got))
    data=dict(authors_selector_sha256=file_sha(AUTHORS/'uherding.py'),eligible_subset=n,cold_ordered_matches=100,post_cold_margins_and_queries=checks,licensed_source='BorealisAI/uherding 75299cd2acaba2a47d5f5218f2b55c28f308aaf7')
    (ROOT/'literal_replay.json').write_text(json.dumps(data,indent=2)+'\n');print('Literal source reproduced every query for cold and all four alternatives.',flush=True)

if __name__=='__main__':main()
