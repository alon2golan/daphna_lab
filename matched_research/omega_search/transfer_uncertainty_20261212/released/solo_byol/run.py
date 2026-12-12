"""On-trajectory CPU replay of the released methods, with the independent bank's native readout."""
import argparse,csv,fcntl,importlib.util,json,os,sys,tempfile,time
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from geometry import ROOT,DATA,CACHE,count,file_sha,sha,validated
from fast import select_sparse

LIB=ROOT.parents[2]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

sys.path.insert(0,str(LIB/'discovery_mass_20261211'))
fitter=load('stock_common_cpu',LIB/'discovery_mass_20261211/run.py');native=fitter.native
mass=load('published_model_posteriors',LIB/'class_mass_transport_20261212/mass_projection.py')
formula=load('released_transfer_weights',ROOT.parent/'weights.py')
ARMS=('paired_margin','transfer_tv','neighbor_conf','point_conf');CHECK=(100,400,800,1400)


def save_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pending.json');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def save_np(path,**data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pending.npz');np.savez_compressed(tmp,**data);tmp.replace(path)


def probabilities(x,z,ids,known,can,cfg,probe):
    # The lab's model is calibrated on a split of the current labels, then the published
    # selector uses forward batches of 128 and torch's float32 softmax on those same weights.
    p,original,info=probe(x,z,ids,known,cfg[0],cfg[1]);path=cfg[1]/'best.pt'
    state=torch.load(path,weights_only=True,map_location='cpu');head=native.evaluate.a.model.MLPClassifierTorch(x.shape[1],256,100)
    head.load_state_dict(state['state_dict']);head.eval();pool=np.arange(len(z));relevant=np.r_[ids,can]
    posterior=np.empty_like(p,dtype=np.float32)
    with torch.inference_mode():
        for subset in (relevant,np.setdiff1d(pool,relevant)):
            for lo in range(0,len(subset),128):
                i=subset[lo:lo+128];posterior[i]=torch.softmax(head(torch.from_numpy(z[i]))/float(info['temperature']),1).numpy()
    top=torch.from_numpy(posterior).topk(2,dim=1).values;margin=(1-(top[:,0]-top[:,1])).numpy()
    np.testing.assert_allclose(margin,original,atol=1e-5,rtol=2e-4)
    return posterior,margin,float(info['temperature']),file_sha(path)


def score(path,method,case,draw,ids,known,rows,obs_sha,x,zt,val,vy,test,truth,cfg):
    budget=len(ids);key=native.study.membership_key(rows[ids],known)
    if path.exists():
        state=json.loads(path.read_text());assert state['membership_key']==key and state['annotation_sha256']==obs_sha;return
    z=native.norm(x[ids]);nearest=np.empty(len(zt),int)
    for lo in range(0,len(zt),512):nearest[lo:lo+512]=(zt[lo:lo+512]@z.T).argmax(1)
    one=100*np.mean(known[nearest]==truth);value=dict(bank='solo_learn_byol',condition=case,draw=draw,seed=0,budget=budget,method=method,annotation_sha256=obs_sha,membership_key=key,one_nn=one,test_count=len(truth))
    if budget in CHECK:
        cache=CACHE/'native';cache.mkdir(exist_ok=True);dest=cache/(key+'.json')
        with (cache/(key+'.lock')).open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if dest.exists():mlp=json.loads(dest.read_text())['mlp']
            else:
                mlp=fitter.native_score(ids,known,x,val,vy,test,truth,cfg);save_json(dest,dict(mlp=mlp))
        value['mlp']=mlp
    save_json(path,value)


def run(cases):
    while not (ROOT/'cold.json').exists():time.sleep(6)
    assert (ROOT/'literal_replay.json').exists()
    x=validated();z=native.norm(x);cfg=fitter.config();torch.set_num_threads(1)
    rows=np.load(DATA/'eligible_rows.npy');val=np.load(DATA/'validation.npy');vy=np.load(DATA/'train_targets.npy')[np.load(DATA/'validation_rows.npy')]
    test=np.load(DATA/'test.npy');truth=np.load(DATA/'test_targets.npy');zt=native.norm(test);cand_size=count()
    d=np.load(CACHE/'distances.npy',mmap_mode='r');graph=sparse.load_npz(CACHE/'positive.npz');near=np.load(CACHE/'neighbors.npy');first=np.load(CACHE/'cold.npy');init_can=np.load(CACHE/'cold_candidates.npy')
    assert sha(first)==json.loads((ROOT/'cold.json').read_text())['selected_sha256'] and sha(near)==json.loads((ROOT/'geometry.json').read_text())['neighbor_sha256']
    probe=mass.native_posterior(native.evaluate,cpu=True);pins=json.loads((LIB/'graph_variance_weight_20261211/portable_full/manifest.json').read_text())['labels']
    for case in cases:
        draw=0 if case in ('clean','cifar100n') else 2026121203;ann=DATA/f'observed_{case}_{draw}.npy';obs_sha=file_sha(ann);assert obs_sha==pins[f'{case}_{draw}'];y=np.load(ann)[rows]
        rngs={m:np.random.RandomState(0) for m in ARMS};hists={m:first.copy() for m in ARMS}
        for m in ARMS:
            np.testing.assert_array_equal(rngs[m].permutation(len(x))[:cand_size(0,100,35000)],init_can)
        for budget in range(100,1401,100):
            for arm in ARMS:
                ids=hists[arm];known=y[ids];round_file=ROOT/'rounds'/case/arm/f'{budget:04d}.npz';receipt=ROOT/'rounds'/case/arm/f'{budget:04d}.json'
                if budget==100:
                    if not round_file.exists():save_np(round_file,local=ids,rows=rows[ids],known=known)
                else:
                    available=np.setdiff1d(np.arange(len(x)),ids);can=rngs[arm].permutation(available)[:cand_size(len(ids),100,35000)]
                    if round_file.exists() and receipt.exists():
                        with np.load(round_file) as h:
                            np.testing.assert_array_equal(h['local'][:-100],ids);grown=h['local'];np.testing.assert_array_equal(h['known'],y[grown]);np.testing.assert_array_equal(h['rows'],rows[grown])
                        assert json.loads(receipt.read_text())['candidate_sha256']==sha(can)
                    else:
                        with tempfile.TemporaryDirectory(dir=CACHE) as td:
                            b=len(ids);cache=CACHE/'probabilities';cache.mkdir(exist_ok=True);key=native.study.membership_key(rows[ids],known);pc=cache/(key+'.npz')
                            if b==100 and pc.exists():
                                with np.load(pc) as f:p=f['p'];margin=f['margin'];tau=float(f['temperature']);cp=str(f['probe_sha256'])
                            else:
                                p,margin,tau,cp=probabilities(x,z,ids,known,can,(cfg,Path(td)/'fit'),probe)
                                if b==100:save_np(pc,p=p,margin=margin,temperature=tau,probe_sha256=cp)
                            w=margin.copy() if arm=='paired_margin' else formula.weights(p,near,np.arange(len(x)),arm)
                            fallback=not np.any(w[can]>0)
                            if fallback:w.fill(1)
                            w[ids]=0
                            g=d[np.ix_(ids,ids)];h=g[np.tril(g,-1)>0].min()
                            picked,exact=select_sparse(graph,d,ids,can,h,w);assert len(np.unique(picked))==100 and np.isin(picked,can).all()
                            grown=np.r_[ids,picked]; save_np(round_file,local=grown,rows=rows[grown],known=y[grown]);save_json(receipt,dict(before=b,after=budget,arm=arm,
                                candidate_sha256=sha(can),posterior_sha256=sha(p),native_margin_sha256=sha(margin),effective_weight_sha256=sha(w),probe_sha256=cp,
                                temperature=tau,bandwidth=float(h),full_eligible_posteriors=len(p),zero_fallback=bool(fallback),strict_row_evaluations=exact))
                    ids=hists[arm]=grown;known=y[ids]
                score(ROOT/'metrics'/case/arm/f'{budget:04d}.json',arm,case,draw,ids,known,rows,obs_sha,x,zt,val,vy,test,truth,cfg)
            print(case,budget,'all four trajectories and matched assessments',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cases',nargs='+');a=p.parse_args();run(a.cases)
