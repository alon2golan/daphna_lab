"""Real released dynamic-bandwidth U-Herding, TypiClust and missing full-pool U orders."""
import argparse,csv,importlib.util,json,tempfile
from functools import partial
from pathlib import Path
import numpy as np
import torch
from native import ROOT,read,sha,config,adapters
from deep_al.vast_noisy.herding20261119 import worker


def save(path,**arrays):
    path.parent.mkdir(exist_ok=True,parents=True);temp=path.with_suffix('.pending.npz');np.savez_compressed(temp,**arrays);temp.replace(path)


def typiclust(bank):
    import released_typiclust as typi
    where,meta,raw,test,truth,rows,val,vy=read(bank)
    dest=ROOT/bank/'orders/typiclust.npz'
    if dest.exists():return
    source=typi.load(typi.RELEASE,'pinned_ty',typi.SOURCE_SHA);loader=typi.load(typi.LOADER,'pinned_fe',typi.LOADER_SHA)
    name='CIFAR100' if bank=='cifar' else 'STL10';loader.DATASET_FEATURES_DICT['train'][name]=str(where/'canonical.npy');source.ds_utils=loader
    source.MiniBatchKMeans=partial(source.MiniBatchKMeans,n_init=3);source.faiss.index_cpu_to_all_gpus=lambda index:index
    np.random.seed(0);hist=np.empty(0,int);left=np.arange(len(raw))
    for b in range(100,1401,100):
        obj=source.TypiClust({'DATASET':{'NAME':name},'RNG_SEED':0},hist,left,100,is_scan=False)
        picked,remaining=obj.select_samples();np.testing.assert_array_equal(np.setdiff1d(left,picked),remaining)
        hist=np.r_[hist,picked];left=remaining
    assert len(set(hist))==1400;save(dest,local=hist,rows=rows[hist],source_sha256=typi.SOURCE_SHA)


def released(bank,index):
    where,meta,raw,test,truth,rows,val,vy=read(bank);tag=list(meta['annotations'])[index];dest=ROOT/bank/'orders'/('released_uherding_'+tag+'.npz')
    if dest.exists():return
    observed=np.load(where/(tag+'.npy'))[rows];cfg=config(bank)
    original=ROOT.parent/'cifar100_published_uherding_byol_20261203/run.py';assert sha(original)=='11f6de6a2dedafee88fbfac0bac25e1cf399063d1971b59f2d4a3bb9e5337275'
    code=original.read_text().replace('"byol"','"simclr"')
    if bank=='stl':code=code.replace('"CIFAR100"','"STL10"')
    ns=dict(__name__='released_u_binding',__file__=str(original));exec(compile(code,str(original),'exec'),ns);ns['verified_source']()
    cls,count=ns['released_selector'](raw);z=adapters.unit_features(raw);ds=torch.utils.data.TensorDataset(torch.from_numpy(z),torch.zeros(len(z),dtype=torch.long))
    rng=np.random.RandomState(0);proof=np.random.RandomState(0);h=np.empty(0,int);left=np.arange(len(rows));stats=[]
    for b in range(100,1401,100):
        tmp=ROOT/bank/'release_progress'/tag/f'{b:04d}';tmp.mkdir(parents=True,exist_ok=True);state=tmp/'round.npz'
        expected=proof.permutation(left)[:count(len(h),100,35000)]
        if state.exists():
            with np.load(state) as f:chosen,candidates,hband,temp=f['chosen'],f['candidates'],float(f['bandwidth']),float(f['temperature']);np.testing.assert_array_equal(f['previous'],h)
            np.testing.assert_array_equal(rng.permutation(left)[:len(candidates)],candidates)
        else:
            with tempfile.TemporaryDirectory() as work:
                chosen,candidates,hband,temp=ns['choose'](cls,count,rng,raw,z,ds,cfg,h,observed[h],left,Path(work))
            save(state,previous=h,chosen=chosen,candidates=candidates,bandwidth=hband,temperature=temp)
        np.testing.assert_array_equal(expected,candidates);assert len(set(chosen))==100 and not np.intersect1d(chosen,h).size
        h=np.r_[h,chosen];left=np.setdiff1d(left,chosen);stats.append([b,float(hband),len(candidates)]);torch.cuda.empty_cache()
    save(dest,local=h,rows=rows[h],known=observed[h],released_geometry=np.asarray(stats));print('released',bank,tag,len(h),flush=True)


def full_u(bank,index):
    where,meta,x,test,truth,rows,val,vy=read(bank);tag=list(meta['annotations'])[index]
    if f'uherding_{tag}.npy' in meta['orders']:return
    assert bank=='stl' and tag.startswith('asym');dest=ROOT/bank/'orders'/('uherding_'+tag+'.npz')
    if dest.exists():return
    hist=np.load(where/'base_orders/maxherding.npy')[:100];z=adapters.unit_features(x);y=np.load(where/(tag+'.npy'))[rows]
    # The full-pool STL parent uses the published selector on the canonical normalized features.
    import ast,time,contextlib,os
    from types import SimpleNamespace
    path=ROOT/'authors/herding.py';metrics=ROOT/'authors/metrics.py';meta_pin=json.loads((ROOT/'stl_source.json').read_text())['pins']
    assert sha(path)==meta_pin['al/herding'] and sha(metrics)==meta_pin['utils/metrics']
    ns=dict(np=np,torch=torch,time=time)
    def fn(p,name):
        s=p.read_text();obj=next(n for n in ast.walk(ast.parse(s)) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name);return ast.get_source_segment(s,obj)
    for source,name in [(path,'compute_norm'),(path,'RBFKernel'),(metrics,'compute_coverage')]:exec(compile(fn(source,name),str(source),'exec'),ns)
    script=fn(path,'select_samples');term='torch.ones(1, len(self.relevant_indices)).float().to(self.device)';assert script.count(term)==1
    exec(compile(script.replace(term,'self.target_weights'),str(path),'exec'),ns);routine=ns['select_samples'];rbf=ns['RBFKernel']('cpu');zz=torch.from_numpy(z);k=rbf.compute_kernel(zz,zz,1.,batch_size=1024).contiguous();cfg=config(bank)
    for b in range(200,1401,100):
        with tempfile.TemporaryDirectory() as temp:w,_=worker.evaluate.calibrated_margin(x,z,hist,y[hist],cfg,Path(temp)/'fit')
        rest=np.setdiff1d(np.arange(len(z)),hist);rel=np.r_[hist,rest];kk=k[rel][:,rel]
        obj=SimpleNamespace(kernel_all=kk,kernel_la=kk[:len(hist)],lSet=hist,relevant_indices=rel,total_uSet=rest,budgetSize=100,device='cpu',kernel_fn=rbf,relevant_features=zz[rel],target_weights=torch.from_numpy(w[rel].astype(np.float32))[None,:])
        with open(os.devnull,'w') as f,contextlib.redirect_stdout(f):pick,other=routine(obj)
        np.testing.assert_array_equal(other,np.setdiff1d(rest,pick));hist=np.r_[hist,pick];assert len(set(hist))==b
    save(dest,local=hist,rows=rows[hist],known=y[hist]);print('full u',bank,tag,len(hist),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('bank');p.add_argument('index',nargs='?',type=int,default=0);a=p.parse_args()
    if a.mode=='typiclust':typiclust(a.bank)
    elif a.mode=='released':released(a.bank,a.index)
    else:full_u(a.bank,a.index)
