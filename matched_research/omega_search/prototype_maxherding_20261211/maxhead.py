"""Replace only the readout of the archived raw MaxHerding purchases."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
P=Path('/cs/labs/daphna/tomn/projects')
PROTO=P/'prototype_transfer_20261211'
TINY=P/'tinyimagenet_consensus_20261211'
sys.path[:0]=[str(PROTO),str(PROTO/'confirmation')]
import transfer as t
from verify import accuracy, read_order, write_csv


def membership(rows,obs):
    h=hashlib.sha256()
    for v in (rows,obs):
        a=np.ascontiguousarray(v,dtype=np.int64);h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def tiny():
    meta=t.read(TINY/'manifest.json');src=Path(meta['bank']);prefix='byol_tiny_imagenet_resnet18_'
    for name,h in meta['pins'].items(): assert t.sha(src/(prefix+name))==h
    assert t.sha(TINY/'eligible_features.npy')==meta['features_sha256']
    assert t.sha(TINY/'eligible.npy')==meta['eligible_sha256'] and t.sha(TINY/'holdout.npy')==meta['holdout_sha256']
    eligible=np.load(TINY/'eligible.npy');hold=np.load(TINY/'holdout.npy');assert len(np.unique(np.r_[eligible,hold]))==100000 and len(eligible)==90000
    raw=np.load(src/(prefix+'train_embeddings.npy'),mmap_mode='r'); x=np.load(TINY/'eligible_features.npy',mmap_mode='r');train_y=np.load(src/(prefix+'train_labels.npy'))
    for lo in range(0,len(x),2048):np.testing.assert_array_equal(x[lo:lo+2048],raw[eligible[lo:lo+2048]])
    y=np.load(src/(prefix+'val_labels.npy'));test=np.load(src/(prefix+'val_embeddings.npy'),mmap_mode='r');np.testing.assert_array_equal(np.bincount(y),np.full(200,50))
    hashes=meta['annotations'];obs={}
    for c,h in hashes.items():
        f=TINY/f'{c}.npy';assert t.sha(f)==h;obs[c]=np.load(f)[eligible]
        assert np.count_nonzero(obs[c]!=train_y[eligible])==meta['eligible_noise_counts'][c]
    targets=np.r_[test,raw[hold]];answers={'official_test':(slice(None,len(y)),y),'heldout_train':(slice(len(y),None),train_y[hold])}
    with np.load(TINY/'orders/maxherding.npz') as f:
        order=f['local'];np.testing.assert_array_equal(eligible[order],f['rows'])
    return x,targets,answers,eligible,order,obs,hashes


def native_archive(bank):
    _,src,view,eligible,ann,obs,truth=t.archive(bank);order=read_order(bank,src,'clean','maxherding',eligible)
    return (np.load(view/'train_features.npy',mmap_mode='r'),np.load(view/'test_features.npy',mmap_mode='r'),
        {'official_test':(slice(None),truth)},eligible,order,obs,{c:h for c,(_,h) in ann.items()})


def feature_banks(bank,x,test,frozen):
    if bank in ('byol','simclr'):
        folder=PROTO/'confirmation'/bank/'geometry';cert=t.read(folder/'manifest.json');banks={}
        for m in ('local','global'):
            files=[folder/f'{m}_{s}.npy' for s in ('train','test')]
            assert all(t.sha(f)==cert['files'][f.name] for f in files)
            banks[m]=tuple(np.load(f,mmap_mode='r') for f in files)
        mu=x.mean(axis=0);banks['simple']=(frozen['unit'](x-mu),frozen['unit'](test-mu))
        return banks,dict(neighbor_hash=cert['neighbor_hash'],geometry_reused=True)
    near=t.neighbors(x);rawhash=hashlib.sha256(near.astype('<i4').tobytes()).hexdigest()
    if bank=='imagenet50':
        assert rawhash==t.read(PROTO/bank/'audit.json')['raw_neighbor_order_sha256']
        proof=dict(neighbor_hash=rawhash,geometry_reused=False,verified_previous_hash=True)
    else:
        archived=np.load(TINY/'nearest13.npy');assert archived.shape==near.shape and not (archived==np.arange(len(x))[:,None]).any()
        different=np.flatnonzero(np.any(np.sort(near,axis=1)!=np.sort(archived,axis=1),axis=1))
        z=frozen['unit'](x.astype(np.float64));max_gap=0.
        for j in different:
            delta=abs(float((z[near[j]]@z[j]).min()-(z[archived[j]]@z[j]).min()));max_gap=max(max_gap,delta)
        if max_gap>3e-5:raise ValueError('Tiny archived neighbors disagree away from a last-bit tie')
        proof=dict(neighbor_hash=rawhash,geometry_reused=False,archived_neighbor_file_sha256=t.sha(TINY/'nearest13.npy'),
            targets_at_changed_neighbor_boundary=len(different),max_cosine_boundary_gap=max_gap)
    banks=frozen['feature_banks'](x,test,near)
    if bank=='imagenet50':
        out=ROOT/bank/'geometry';out.mkdir(exist_ok=True,parents=True)
        for m in ('local','global'):
            for s,arr in zip(('train','test'),banks[m]):np.save(out/f'{m}_{s}.npy',arr)
        (out/'manifest.json').write_text(json.dumps(dict(neighbor_hash=rawhash,files={p.name:t.sha(p) for p in out.glob('*.npy')}),indent=2))
    return banks,proof


def run(bank):
    x,test,samples,eligible,order,obs,hashes=(tiny() if bank=='tinyimagenet' else native_archive(bank))
    assert len(np.unique(order))==len(order)==1400 and order.min()>=0 and order.max()<len(x)
    frozen=t.original(False); z,v=frozen['unit'](x),frozen['unit'](test)
    banks,proof=feature_banks(bank,x,test,frozen);dest=ROOT/bank;dest.mkdir(parents=True,exist_ok=True)
    proof.update(bank=bank,eligible=len(x),acquisition='archived raw MaxHerding',acquired=1400,
        global_order_sha256=hashlib.sha256(eligible[order].astype('<i8').tobytes()).hexdigest(),labels='all purchased',annotations=hashes)
    (dest/'audit.json').write_text(json.dumps(proof,indent=2)); results=[]
    for c,y in obs.items():
        for b in t.BUDGETS:
            ids=order[:b];known=y[ids]
            preds={m:frozen['predict'](*banks[m],ids,known,euclidean=m=='simple') for m in ('local','global','simple')}
            preds['one_nn_all']=frozen['classify'](v,z[ids],known)
            for split,(sl,truth) in samples.items():
                row=dict(bank=bank,sample=split,condition=c,budget=b,seed=0,annotation_sha256=hashes[c],
                    membership_key=membership(eligible[ids],known),test_count=len(truth),represented_classes=len(np.unique(known)))
                for method,pred in preds.items():
                    micro,macro=accuracy(pred[sl],truth);row[method]=macro;row[method+'_overall']=micro
                results.append(row)
        write_csv(dest/'accuracy.csv',results); print(bank,c,'finished',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('bank',choices=['byol','simclr','imagenet50','tinyimagenet']);run(cli.parse_args().bank)
