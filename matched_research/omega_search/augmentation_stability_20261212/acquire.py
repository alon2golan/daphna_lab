"""Complete eligible-pool ProbCover replays and two-view target agreement."""
import argparse,ast,contextlib,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from features import CACHE, CIF, LAB, ROOT, STL, digest

ARCH=LAB/'graph_variance_weight_20261211';sys.path[:0]=[str(ARCH/'local_simclr'),str(ARCH)]
from select_local import release_query


def function_from(path,name,ns):
    code=path.read_text();func=next(n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.get_source_segment(code,func),str(path),'exec'),ns);return ns[name]


def stock_query():
    file=LAB/'probcover_all/run.py';assert digest(file)=='1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17'
    invoke=function_from(file,'query',dict(np=np,pd=pd,SimpleNamespace=SimpleNamespace,os=os,redirect_stdout=contextlib.redirect_stdout))
    plain,weighted=release_query();return invoke,SimpleNamespace(select_samples=plain),weighted


def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)


def geometry(bank):
    out=CACHE/bank;out.mkdir(parents=True,exist_ok=True)
    raw=np.load(CIF/'eligible.npy' if bank=='cifar' else STL/'train_features.npy');z=unit(raw)
    kernel=CIF/'kernel.npy' if bank=='cifar' else out/'kernel.npy'
    if not kernel.exists():
        t=torch.from_numpy(z);k=torch.exp(-torch.cdist(t,t).square());np.save(kernel,k.numpy())
    mat=np.load(kernel,mmap_mode='r');dst=out/'edges.npz';near=out/'near.npy'
    if not dst.exists():
        if bank=='cifar':
            blocks=[];threshold=np.float32(np.exp(-.65**2))
            for i in range(0,len(z),64):
                a=np.asarray(mat[i:i+64]);mask=a>threshold;ii,jj=np.nonzero(np.abs(a-threshold)<2e-6)
                if len(ii):mask[ii,jj]=np.linalg.norm(z[i+ii]-z[jj],axis=1)<.65
                blocks.append(sparse.csr_matrix(mask))
            edges=sparse.vstack(blocks,format='csr');expected=json.loads((ARCH/'portable_full/geometry.json').read_text())['radius_edges']
        else:
            t=torch.from_numpy(z);edges=sparse.csr_matrix((torch.cdist(t,t)<.65).numpy());expected=json.loads((ARCH/'portable_stl/orders.json').read_text())['pc_edges']
        assert edges.nnz==expected and np.all(edges.diagonal());sparse.save_npz(dst,edges,compressed=False)
    if not near.exists():
        fn=function_from(LAB/'provisional_agreement_20261212/acquire.py','neighbors',dict(np=np));np.save(near,fn(mat))
    return mat,z,np.stack(sparse.load_npz(dst).nonzero()),np.load(near)


def update(indices,best,owner,*,kernel=None,encoded=None):
    assert (kernel is None)!=(encoded is None)
    for start in range(0,len(indices),20):
        take=np.asarray(indices[start:start+20],dtype=int)
        if kernel is None:
            scores=encoded[take]@encoded.T
            np.multiply(scores,2,out=scores);np.subtract(2,scores,out=scores);np.maximum(scores,0,out=scores);np.negative(scores,out=scores);np.exp(scores,out=scores)
        else:scores=kernel[take]
        pos=scores.argmax(axis=0);hi=scores[pos,np.arange(len(best))];changed=hi>best
        best[changed]=hi[changed];owner[changed]=take[pos[changed]]


def run(bank,mode):
    torch.set_num_threads(2);kernel,canonical,edges,near=geometry(bank);n=len(canonical)
    if mode=='prepare':return
    output=ROOT/bank;output.mkdir(exist_ok=True)
    dir_=output/'orders';dir_.mkdir(exist_ok=True)
    reference=np.load((CIF/'orders' if bank=='cifar' else STL.parent/'orders')/'probcover.npy');assert len(reference)==len(set(reference))==1400
    eligible=np.load(CIF/'eligible_rows.npy') if bank=='cifar' else np.arange(n)
    if mode in ('flip','permuted'):
        audit=json.loads((output/'features.json').read_text());fp=CACHE/bank/'flipped.npy';assert digest(fp)==audit['flipped_sha256'];views=unit(np.load(fp))
    native,plain,weighted=stock_query();h=np.empty(0,int);ones=np.ones(n);trace=[]
    cbest=np.zeros(n,dtype=np.float32);cowners=np.full(n,-1);fbest=cbest.copy();fowners=cowners.copy()
    for step in range(14):
        temporary=np.asarray(native(plain,None,edges,h,ones),dtype=int)
        if mode=='unit':
            picked=np.asarray(native(plain,weighted,edges,h,ones),dtype=int);np.testing.assert_array_equal(picked,temporary)
            np.testing.assert_array_equal(picked,reference[step*100:(step+1)*100]);omega=ones
        else:
            if step==0:np.testing.assert_array_equal(temporary,reference[:100])
            b,own=cbest.copy(),cowners.copy();update(temporary,b,own,kernel=kernel)
            if mode=='neighbor':omega=(1+np.sum(own[near]==own[:,None],axis=1))/14
            else:
                fb,fo=fbest.copy(),fowners.copy();update(temporary,fb,fo,encoded=views);assert min(own)>=0 and min(fo)>=0
                omega=(1+(own==fo).astype(float))/2
                if mode=='permuted':
                    old_ones=np.sum(omega==1);omega=np.random.default_rng(2026121242+step).permutation(omega);assert np.sum(omega==1)==old_ones
            picked=np.asarray(native(plain,weighted,edges,h,omega),dtype=int)
            update(picked,cbest,cowners,kernel=kernel)
            if mode in ('flip','permuted'):update(picked,fbest,fowners,encoded=views)
        assert len(picked)==100 and len(set(picked))==100 and not np.intersect1d(h,picked).size
        trace.append(dict(budget=100*(step+1),mean_weight=float(omega.mean()),stable_fraction=float(np.mean(omega==1)),
                          proposal_overlap=len(np.intersect1d(picked,temporary)),unit_prefix_overlap=len(np.intersect1d(np.r_[h,picked],reference[:100*(step+1)]))))
        h=np.r_[h,picked]
        if step in (0,3,7,13):print(bank,mode,step+1,trace[-1],flush=True)
    src=dir_/(mode+'.npz');tmp=src.with_suffix('.pending.npz');np.savez_compressed(tmp,local=h,rows=eligible[h]);tmp.replace(src)
    (output/(mode+'_audit.json')).write_text(json.dumps(dict(method=mode,geometry='canonical-only fixed-radius ProbCover',eligible=n,
       baseline_replay=int(len(reference)) if mode=='unit' else None,order_sha256=digest(src),trace=trace),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank',choices=('cifar','stl'));p.add_argument('mode',choices=('prepare','unit','neighbor','flip','permuted'));a=p.parse_args();run(a.bank,a.mode)
