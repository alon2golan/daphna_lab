"""Actual published classical selector on the existing independently extracted full SimCLR bank."""
import argparse
import csv
import hashlib
import inspect
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from daem_binding import execute,initial,load
from daem_audit import verify

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'prototype_jackknife_20261212'))
from orders import CASES,DATA,checked_inputs,sha
from score import config,native,native_score,nearest
SOURCE=Path(os.environ.get('DAEM_SOURCE','/private/tmp/al-paper-controls-20261212/DAEM/deep-al/pycls/al/UMMD.py'))
OUT=ROOT/'fresh_simclr'


def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.pending')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def trained_head(raw,z,order,y,cfg):
    ev=native.evaluate;input_src=Path(inspect.getfile(ev.calibrated_margin));assert sha(input_src)=='048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc'
    source=inspect.getsource(ev.calibrated_margin);ns=dict(ev.__dict__);ns['logits']=lambda model,features:ev.logits(model,features,device='cpu')
    exec(compile(source.replace('"cuda"','"cpu"'),str(input_src),'exec'),ns)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)/'fit';_,rec=ns['calibrated_margin'](raw,z,order,y,cfg,folder)
        checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        head=ev.a.model.MLPClassifierTorch(raw.shape[1],256,100)
        head.load_state_dict(checkpoint['state_dict']);head.eval()
    return head,float(rec['temperature'])


def acquire(case):
    rows,conditions=checked_inputs();draw,pin,obs=conditions[case];cfg=config()
    raw=np.load(DATA/'eligible.npy');z=native.norm(raw)
    cls=load(SOURCE,raw,'CIFAR100');nfull=len(np.load(DATA/'train_targets.npy'))
    random,rng,torchstate=initial(rows,nfull)
    np.testing.assert_array_equal(rows[random],np.random.RandomState(0).permutation(nfull)[:len(rows)])
    chosen=random[:500].copy();left=random[500:].copy()
    out=OUT/'orders';out.mkdir(parents=True,exist_ok=True);path=out/f'{case}.npz'
    trace=[]
    if path.exists():
        with np.load(path) as h:
            chosen,left=h['local'],h['remaining'];torchstate=torch.from_numpy(h['torch_rng'])
            rng.set_state(('MT19937',h['np_keys'],int(h['np_pos']),0,0.));np.testing.assert_array_equal(obs[chosen],h['known'])
            np.testing.assert_array_equal(rows[chosen],h['rows']);assert str(h['annotation'])==pin
            trace=h['trace'].tolist()
        np.testing.assert_array_equal(chosen[:500],random[:500]);assert len(np.unique(np.r_[chosen,left]))==len(raw)
    def checkpoint():
        state=rng.get_state();tmp=path.with_suffix('.pending')
        with tmp.open('wb') as f:np.savez_compressed(f,local=chosen,rows=rows[chosen],known=obs[chosen],remaining=left,annotation=pin,draw=draw,
            np_keys=state[1],np_pos=state[2],torch_rng=torchstate.numpy(),trace=np.array(trace,dtype=float).reshape(-1,3))
        tmp.replace(path)
    checkpoint()
    while len(chosen)<1400:
        torch.set_num_threads(1);head,native_tau=trained_head(raw,z,chosen,obs[chosen],cfg)
        torch.set_num_threads(int(os.environ.get('DAEM_THREADS','3')))
        q,left,torchstate,width=execute(cls,'CIFAR100',z,chosen,left,head,'cpu',rng,torchstate)
        assert not np.isin(q,chosen).any();chosen=np.r_[chosen,q];trace.append([len(chosen),width,native_tau]);checkpoint()
        print('DAEM',case,len(chosen),'bandwidth',width,flush=True)


def score(case):
    rows,conditions=checked_inputs();draw,pin,obs=conditions[case];cfg=config()
    x,test,val,global_y,truth=(np.load(DATA/(s+'.npy')) for s in ('eligible','test','validation','train_targets','test_targets'))
    vy=global_y[np.load(DATA/'validation_rows.npy')];z,zt=nearest.norm(x),nearest.norm(test)
    random,_,_=initial(rows,len(global_y));orders={'random500_control':random[:1400]}
    with np.load(OUT/'orders'/f'{case}.npz') as h:
        assert str(h['annotation'])==pin;orders['published_daem_margin']=h['local'];np.testing.assert_array_equal(h['known'],obs[h['local']]);np.testing.assert_array_equal(h['rows'],rows[h['local']])
    assert len(orders['published_daem_margin'])==1400
    results=[];cache={}
    for method,order in orders.items():
        best=np.full(len(test),-np.inf);winners=np.zeros(len(test),int)
        for b in range(100,1401,100):
            chosen=order[:b];block=chosen[-100:];s=z[block]@zt.T;ix=s.argmax(0);v=s[ix,np.arange(len(test))];update=v>best
            best[update]=v[update];winners[update]=block[ix[update]];mem=native.study.membership_key(rows[chosen],obs[chosen])
            if mem not in cache:cache[mem]=native_score(chosen,obs[chosen],x,val,vy,test,truth,cfg)
            results.append(dict(bank='fresh_simclr',condition=case,seed=0,draw=draw,budget=b,method=method,annotation_sha256=pin,membership_key=mem,
                test_count=len(truth),mlp=cache[mem],one_nn=100*np.mean(obs[winners]==truth),random_prefix=b<=500))
            write_rows(OUT/'scores'/f'{case}.csv',results)
        print('SCORED',case,method,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','run']);p.add_argument('conditions',nargs='*');a=p.parse_args()
    verify(SOURCE)
    if a.action=='run':
        for case in a.conditions:
            assert case in CASES;acquire(case);score(case)
