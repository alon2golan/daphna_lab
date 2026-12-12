import ast
from contextlib import redirect_stdout
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from assignment import BUDGETS,profiles
from clusters import sha

HERE=Path(__file__).resolve().parent
P=HERE.parent
OUT=HERE/'recovered_byol'
DATA=Path('/private/tmp/local-bank-recovery-20261212/byol')
UP=P/'local_bank_recovery_20261212'
CASES=('clean','sym20','sym30','sym40','sym50','cifar100n')
FOUR=(100,400,800,1400)
CORE=('maxherding','probcover','uherding')


def inputs():
    manifest=json.loads((UP/'byol_manifest.json').read_text())
    cert=UP/'byol_geometry.json'
    if cert.exists():geo=json.loads(cert.read_text())
    else:
        # The released balls and first 1,400-unit ProbCover order can be verified before MaxHerding finishes.
        balls=sparse.load_npz(DATA/'balls.npz')
        assert balls.shape==(45000,45000) and balls.nnz==870672 and balls.diagonal().all()
        geo={'radius':.65,'files':{n:sha(DATA/n) for n in ['balls.npz','orders/probcover.npy']}}
    geo['released_selector_adapter']=sha(P/'probcover_all/run.py')
    assert manifest==json.loads((DATA/'manifest.json').read_text())
    assert geo['radius']==.65
    eligible=np.load(DATA/'eligible_rows.npy')
    assert sha(DATA/'eligible_rows.npy')==manifest['eligible_rows_sha256']
    human=Path('/private/tmp/gv-local-simclr-20261211/human')
    clean=np.load(DATA/'train_targets.npy');np.testing.assert_array_equal(clean,np.load(human/'clean.npy'))
    np.testing.assert_array_equal(np.load(DATA/'observed_cifar100n_0.npy'),np.load(human/'human.npy'))
    for name in ['eligible','test','validation']:assert sha(DATA/(name+'.npy'))==manifest['splits'][name]['sha256']
    assert sha(DATA/'test_targets.npy')==manifest['full_test_fine_sha256']
    cases={}
    for c in CASES:
        draw=0 if c in ['clean','cifar100n'] else 2026121203
        path=DATA/f'observed_{c}_{draw}.npy';pin=sha(path)
        assert pin==manifest['annotations'][f'{c}_{draw}']
        cases[c]=(draw,pin,np.load(path)[eligible])
    assert sha(DATA/'orders/probcover.npy')==geo['files']['orders/probcover.npy']
    return eligible,cases,geo,np.load(DATA/'orders/probcover.npy')


def query_handle(geo):
    sys.path.insert(0,str(P/'graph_variance_weight_20261211/local_simclr'))
    from select_local import release_query
    assert sha(DATA/'balls.npz')==geo['files']['balls.npz']
    pairs=np.array(sparse.load_npz(DATA/'balls.npz').nonzero())
    support=P/'probcover_all/run.py'
    assert sha(support)=='1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17'
    source=support.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='query')
    ns=dict(np=np,pd=pd,SimpleNamespace=SimpleNamespace,os=os,redirect_stdout=redirect_stdout)
    exec(compile(ast.get_source_segment(source,node),str(support),'exec'),ns)
    old,new=release_query();obj=SimpleNamespace(select_samples=old)
    return lambda ids,w,unit=False:np.asarray(ns['query'](obj,None if unit else new,pairs,ids,w),dtype=int)


def orders(arm):
    eligible,cases,geo,raw=inputs();q=query_handle(geo)
    with np.load(OUT/'partition.npz') as z:
        group=z['groups'];np.testing.assert_array_equal(z['eligible'],eligible)
    assert sha(OUT/'partition.npz')==json.loads((OUT/'partition.json').read_text())['file_sha256']
    if arm=='assignment_pc':
        ids=np.empty(0,int);one=np.ones(len(eligible))
        for b in BUDGETS:
            old=q(ids,one,unit=True);np.testing.assert_array_equal(old,q(ids,one));np.testing.assert_array_equal(old,raw[b-100:b]);ids=np.r_[ids,old]
        (OUT/'pc_replay.json').write_text(json.dumps(dict(identical_official_and_weighted=1400,original_order=geo['files']['orders/probcover.npy'],radius=geo['radius'],balls=geo['files']['balls.npz'],adapter=geo['released_selector_adapter']),indent=2)+'\n')
    (OUT/'orders').mkdir(exist_ok=True);(OUT/'traces').mkdir(exist_ok=True)
    for case,(draw,pin,labels) in cases.items():
        dest=OUT/'orders'/f'{case}_{arm}.npz'
        if dest.exists():continue
        ids=raw[:100].copy();known=labels[ids];trace=[]
        for b in BUDGETS[:-1]:
            w,alternative,line=profiles(group,ids,known,100,arm)
            new=q(ids,w)
            if b in (100,700,1300):line['same_history_ablation_batch_overlap']=len(np.intersect1d(new,q(ids,alternative)))
            ids=np.r_[ids,new];known=np.r_[known,labels[new]]
            assert len(ids)==len(np.unique(ids))
            line['overlap_with_direct_parent']=len(np.intersect1d(ids,raw[:len(ids)]))
            trace.append(line)
        temp=dest.with_suffix('.pending.npz');np.savez_compressed(temp,local=ids,rows=eligible[ids],known=known);temp.replace(dest)
        (OUT/'traces'/f'{case}_{arm}.json').write_text(json.dumps(trace,indent=2)+'\n')
        print(case,arm,len(ids),flush=True)


def score(arm):
    eligible,cases,geo,raw=inputs()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(P/'discovery_mass_20261211'))
    from run import config,native,native_score
    cfg=config();x=np.load(DATA/'eligible.npy');test=np.load(DATA/'test.npy');truth=np.load(DATA/'test_targets.npy')
    val=np.load(DATA/'validation.npy');vy=np.load(DATA/'train_targets.npy')[np.load(DATA/'validation_rows.npy')]
    X=native.norm(x);T=native.norm(test)
    (OUT/'cells').mkdir(exist_ok=True)
    for c,(draw,pin,rawy) in cases.items():
        casefile=OUT/'cells'/f'{arm}_{c}.csv'
        rows=list(csv.DictReader(casefile.open())) if casefile.exists() else []
        done={(r['metric'],int(r['budget'])):r for r in rows}
        with np.load(OUT/'orders'/f'{c}_{arm}.npz') as z:
            ids=z['local'];np.testing.assert_array_equal(z['rows'],eligible[ids]);np.testing.assert_array_equal(z['known'],rawy[ids])
        np.testing.assert_array_equal(ids[:100],raw[:100])
        best=np.full(len(truth),-np.inf);nearest=np.zeros(len(truth),int)
        refs=UP/'byol_references/cells'/f'probcover_{c}.csv'
        by_key={}
        if refs.exists():
            for r in csv.DictReader(refs.open()):
                assert r['annotation_sha256']==pin
                by_key[r['metric'],r['membership_key']]=float(r['accuracy'])
        for b in BUDGETS:
            pick=ids[b-100:b];block=X[pick]@T.T;j=block.argmax(0);v=block[j,np.arange(len(truth))];mask=v>best
            best[mask]=v[mask];nearest[mask]=pick[j[mask]]
            key=native.study.membership_key(eligible[ids[:b]],rawy[ids[:b]])
            for metric in ['one_nn','mlp']:
                if metric=='mlp' and b not in FOUR:continue
                if (metric,b) in done:
                    assert done[metric,b]['membership_key']==key;continue
                value=100*np.mean(rawy[nearest]==truth) if metric=='one_nn' else (by_key[metric,key] if (metric,key) in by_key else native_score(ids[:b],rawy[ids[:b]],x,val,vy,test,truth,cfg))
                rows.append(dict(bank='recovered_byol',method=arm,condition=c,draw=draw,seed=0,budget=b,metric=metric,accuracy=value,
                                 test_count=len(truth),annotation_sha256=pin,membership_key=key))
                tmp=casefile.with_suffix('.pending');pd.DataFrame(rows).to_csv(tmp,index=False,float_format='%.6f');tmp.replace(casefile)
        print(arm,c,'scored',flush=True)


if __name__=='__main__':
    mode,arm=sys.argv[1:]
    with (OUT/(arm+'_'+mode+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if mode=='orders':orders(arm)
        else:score(arm)
