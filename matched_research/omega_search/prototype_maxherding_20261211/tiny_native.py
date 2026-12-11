"""Gated 300-epoch all-label native heads on Tiny ImageNet's archived purchases."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
from maxhead import ROOT,TINY,P,t,write_csv,membership


def fit(index):
    from native import worker
    from deep_al.vast_noisy.submission20261019 import membership as native_membership,training
    folder=ROOT/'tinyimagenet'
    conditions=t.read(folder/'gate.json')['native_conditions']
    tasks=[(c,m) for c in conditions for m in ['maxherding','uherding','probcover','pc_calibrated','released_typiclust']]
    c,m=tasks[index];meta=t.read(TINY/'manifest.json');source=Path(meta['bank']);prefix='byol_tiny_imagenet_resnet18_'
    for name,h in meta['pins'].items():assert t.sha(source/(prefix+name))==h
    for f,h in [('eligible.npy',meta['eligible_sha256']),('holdout.npy',meta['holdout_sha256']),(c+'.npy',meta['annotations'][c])]:assert t.sha(TINY/f)==h
    ids=np.load(TINY/'eligible.npy');v=np.load(TINY/'holdout.npy');assert len(v)==10000 and not np.intersect1d(ids,v).size
    name=m+'_'+c if m=='uherding' else m
    with np.load(TINY/'orders'/f'{name}.npz') as f:rows=f['rows'];np.testing.assert_array_equal(rows,ids[f['local']]);assert len(np.unique(rows))==1400
    obs=np.load(TINY/(c+'.npy'))[rows];raw=np.load(source/(prefix+'train_embeddings.npy'),mmap_mode='r');test=np.load(source/(prefix+'val_embeddings.npy'),mmap_mode='r')
    valid_y=np.load(source/(prefix+'train_labels.npy'))[v];truth=np.load(source/(prefix+'val_labels.npy'));unit_test=worker.a.unit_features(test)
    cfg=worker.a.configuration(epochs=300,seed=0,workers=0);cfg.defrost();cfg.MODEL.NUM_CLASSES=200;cfg.MODEL.FEATURE_DIM=512
    with (folder/'references.csv').open() as f:archive={int(r['budget']):r for r in csv.DictReader(f) if r['condition']==c and r['method']==m and r['sample']=='official_test'}
    result=[]
    for b in [100,400,800,1400]:
        key=membership(rows[:b],obs[:b]);assert archive[b]['membership_key']==key==worker.study.membership_key(rows[:b],obs[:b])
        cache=folder/'native_cache'/f'{key}.json'
        with worker.lock(cache.with_suffix('.lock')):
            if not cache.exists():
                xv=np.r_[raw[rows[:b]],raw[v]];q=np.full((len(xv),200),1/200,dtype=np.float32);conf=np.ones(len(xv),dtype=np.float32)
                vi=np.arange(b,len(xv));group=native_membership.make(q,conf,np.zeros(len(xv),bool),np.arange(b),obs[:b],vi,'observed_ce')
                with tempfile.TemporaryDirectory() as work:
                    model,_=training.fit(xv,200,group,q,conf,vi,valid_y,test,cfg,Path(work)/'fit',device='cuda')
                    pred=worker.evaluate.logits(model,unit_test).argmax(axis=1)
                nn,_=worker.evaluate.one_nn(worker.a.unit_features(raw[rows[:b]]),obs[:b],unit_test)
                worker.write(cache,dict(mlp=100*np.mean(pred==truth),one_nn=100*np.mean(nn==truth),test_count=len(truth)))
        score=t.read(cache);assert score['test_count']==10000 and abs(score['one_nn']-float(archive[b]['one_nn']))<=.020001
        result.append(dict(bank='tinyimagenet',sample='official_test',method=m,condition=c,budget=b,seed=0,annotation_sha256=meta['annotations'][c],membership_key=key,**score))
        out=folder/'native';out.mkdir(exist_ok=True);write_csv(out/f'{c}_{m}.csv',result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('index',type=int);fit(cli.parse_args().index)
