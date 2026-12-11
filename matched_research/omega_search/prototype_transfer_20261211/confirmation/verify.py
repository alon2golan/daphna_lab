"""Paired official and held-out retained-set checks for both original NPC acquisitions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import transfer as t


def accuracy(pred,truth):
    hits=(pred==truth)
    return 100*hits.mean(),100*np.mean(np.bincount(truth,weights=hits)/np.bincount(truth))


def read_order(bank,src,case,m,eligible):
    if bank=='byol':
        if m=='probcover':
            with np.load(t.P/'cifar100_probcover_all_20261202/runs/clean/probcover/history.npz') as h:
                local,rows=h['local_indices'][:1400],h['global_rows'][:1400]
        else:
            old=t.P/'cifar100_herding_20261119/study'
            if m=='maxherding':case='clean'
            elif case=='sym40':old=t.P/'cifar100_grid_fill_20261201'
            elif case=='cifar100n':old=t.P/'cifar100n_expansion_20261129/herding/reference'
            rows=np.load(old/'trajectories'/f'{case}_{m}'/'inputs_1400/partitions/labeled_indices.npy')
            inverse=np.full(50000,-1,int); inverse[eligible]=np.arange(len(eligible));local=inverse[rows]
    else:
        kind=case if (m=='uherding' or bank=='imagenet50') else 'geometry'
        with np.load(src/'orders'/kind/f'{m}.npz') as h:local,rows=h['local'][:1400],h['rows'][:1400]
    assert len(np.unique(local))==len(local)==1400 and local.min()>=0
    np.testing.assert_array_equal(rows,eligible[local]);return local


def write_csv(file,records):
    tmp=file.with_suffix('.pending')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    tmp.replace(file)


def run(bank):
    archive,src,view,eligible,annotation,obs,official_y=t.archive(bank)
    image=bank=='imagenet50'
    if image:
        valpath=src/'inputs/validation.npy';d=src/'inputs/bank';xfull=d/'train_features.npy';yfull=d/'train_targets.npy'
    else:
        valpath=src/'inputs/partitions/validation_indices.npy';f=t.read(src/'inputs/provenance.json')['files'];xfull=f['train.features'];yfull=f['train.labels']
    ids=np.load(valpath);val_y=np.load(yfull)[ids]
    assert len(np.unique(ids))==len(ids)==(6427 if image else 5000) and not np.intersect1d(ids,eligible).size
    assert len(np.unique(val_y))==len(np.unique(official_y))
    x=np.load(view/'train_features.npy',mmap_mode='r'); official=np.load(view/'test_features.npy',mmap_mode='r')
    assessment=np.r_[official,np.load(xfull,mmap_mode='r')[ids]]
    n=len(official_y);all_y=np.r_[official_y,val_y]; frozen=t.original(False)
    eligible_unit=frozen['unit'](x);assessment_unit=frozen['unit'](assessment)
    near=t.neighbors(x); digest=hashlib.sha256(near.astype('<i4').tobytes()).hexdigest()
    assert digest==t.read(t.ROOT/bank/'audit.json')['raw_neighbor_order_sha256']
    banks=frozen['feature_banks'](x,assessment,near);dest=ROOT/bank;g=dest/'geometry';g.mkdir(parents=True,exist_ok=True)
    for m in ('local','global'):
        np.save(g/f'{m}_train.npy',banks[m][0]);np.save(g/f'{m}_test.npy',banks[m][1][:n])
    np.save(g/'neighbors.npy',near)
    manifest=dict(bank=bank,test_count=n,validation_count=len(ids),heldout_ids_sha256=t.sha(valpath),
        neighbor_hash=digest,files={p.name:t.sha(p) for p in g.glob('*.npy')})
    (g/'manifest.json').write_text(json.dumps(manifest,indent=2))
    with (t.ROOT/bank/'accuracy.csv').open() as f: old={(r['condition'],int(r['budget'])):r for r in csv.DictReader(f)}
    outputs=[]
    for c,(_,h) in annotation.items():
        histories={m:t.historical(archive,src,bank,c,m,eligible,obs[c],h) for m in ('npc','weighted_npc')}
        orders={m:read_order(bank,src,c,m,eligible) for m in ['probcover','maxherding','uherding']}
        for b in t.BUDGETS:
            predictions={}
            for acquisition,cells in histories.items():
                sel,labels,record,_=cells[b]
                for m in ('local','global','simple'):
                    pred=frozen['predict'](*banks[m],sel,labels,euclidean=m=='simple');predictions[acquisition+'_'+m]=pred
                    if acquisition=='npc' and m in ('local','global'):
                        key=m+'_prediction_sha256'
                        assert hashlib.sha256(pred[:n].astype('<i8').tobytes()).hexdigest()==old[c,b][key]
                predictions[acquisition+'_retained_one_nn']=frozen['classify'](assessment_unit,eligible_unit[sel],labels)
            for m,order in orders.items():
                q=order[:b];predictions[m+'_acquired_one_nn']=frozen['classify'](assessment_unit,eligible_unit[q],obs[c][q])
            for split,sl in [('official_test',slice(None,n)),('heldout_train',slice(n,None))]:
                truth=all_y[sl]
                for m,pred in predictions.items():
                    micro,macro=accuracy(pred[sl],truth)
                    outputs.append(dict(bank=bank,condition=c,budget=b,seed=0,annotation_sha256=h,sample=split,method=m,
                                        macro=macro,overall=micro,test_count=len(truth)))
        write_csv(dest/'accuracy.csv',outputs);print(bank,c,'completed',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('bank',choices=['byol','simclr','imagenet50']);run(cli.parse_args().bank)
