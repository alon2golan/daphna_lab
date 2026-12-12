"""Identical canonical-feature MLP evaluation for every acquisition arm."""
import argparse,csv,hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
import torch
from deep_al.vast_noisy.herding20261119 import evaluate,study
from deep_al.vast_noisy.submission20261019 import adapters,membership,training

ROOT=Path(__file__).resolve().parent
DEVICE=os.environ.get('FLIP_EVAL_DEVICE','cuda')
FOUR=(100,400,800,1400)
METHODS=('unit','flip','neighbor','permuted','maxherding','uherding','released_uherding','typiclust')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for s in iter(lambda:f.read(2**20),b''):h.update(s)
    return h.hexdigest()

def read(bank):
    where=Path(os.environ.get('FLIP_INPUTS',ROOT/'inputs'))/bank;meta=json.loads((where/'manifest.json').read_text())
    assert all(sha(where/k)==v for k,v in meta['inputs'].items()) and all(sha(where/(k+'.npy'))==v for k,v in meta['annotations'].items())
    clean=np.load(where/'full_clean.npy')
    if bank=='cifar':
        np.testing.assert_array_equal(clean,np.load(where/'official_clean.npy'));np.testing.assert_array_equal(np.load(where/'official_human.npy'),np.load(where/'cifar100n_0.npy'))
        assert sha(where/'official_human.npy')=='fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319'
    ids=np.load(where/'eligible.npy');assert len(set(ids))==len(ids)==meta['eligible']
    x=np.load(where/'canonical.npy');v=np.load(where/'test.npy');truth=np.load(where/'truth.npy');np.testing.assert_array_equal(np.bincount(truth),np.full(100 if bank=='cifar' else 10,100 if bank=='cifar' else 800))
    if bank=='cifar':
        val=np.load(where/'validation.npy');valrows=np.load(where/'validation_rows.npy');assert not np.intersect1d(ids,valrows).size;vy=clean[valrows]
    else:
        val=np.zeros((1,x.shape[1]),np.float32);val[0,0]=1;vy=np.array([0])
    return where,meta,x,v,truth,ids,val,vy

def config(bank):
    cfg=adapters.configuration(dataset='cifar100',epochs=300,seed=0,workers=0)
    if bank=='stl':cfg.defrost();cfg.MODEL.NUM_CLASSES=10;cfg.MODEL.FEATURE_DIM=512
    return cfg

def order(bank,where,meta,tag,method,rows,observed):
    if method=='maxherding' or (method=='uherding' and ('uherding_'+tag+'.npy') in meta['orders']):
        filename='maxherding.npy' if method=='maxherding' else 'uherding_'+tag+'.npy';f=where/'base_orders'/filename
        assert sha(f)==meta['orders'][filename];ids=np.load(f)
    else:
        name=(method+'_'+tag) if method in ('uherding','released_uherding') else method
        f=ROOT/bank/'orders'/(name+'.npz')
        if not f.is_file():return None
        with np.load(f) as blob:
            ids=blob['local'];np.testing.assert_array_equal(rows[ids],blob['rows'])
            if 'known' in blob:np.testing.assert_array_equal(observed[ids],blob['known'])
        if method=='unit':np.testing.assert_array_equal(ids,np.load(where/'base_orders/probcover.npy'))
    assert len(ids)==len(set(ids))==1400 and min(ids)>=0 and max(ids)<len(rows)
    return ids

def fit_one(x,test,truth,ids,observed,val,vy,cfg,bank):
    n=len(ids);vrows=np.arange(n,n+len(val));all_x=np.r_[x[ids],val];classes=100 if bank=='cifar' else 10
    q=np.full((len(all_x),classes),1/classes,np.float32);c=np.ones(len(all_x),np.float32)
    group=membership.make(q,c,np.zeros(len(c),bool),np.arange(n),observed,vrows,'observed_ce')
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)/'fit';model,history=training.fit(all_x,classes,group,q,c,vrows,vy,test,cfg,out,device=DEVICE)
        if bank=='stl':
            cp=torch.load(out/'final.pt',weights_only=True,map_location='cpu');assert cp['epoch']==300;model.load_state_dict(cp['state_dict']);epoch=300
        else:epoch=history['best_epoch']
        pred=evaluate.logits(model,adapters.unit_features(test),device=DEVICE).argmax(1)
    return dict(mlp=100*np.mean(pred==truth),epoch=int(epoch),prediction_sha256=hashlib.sha256(pred.astype('<i2').tobytes()).hexdigest())

def records(path,data):
    tmp=path.with_suffix('.pending');w=tmp.open('w',newline='');writer=csv.DictWriter(w,fieldnames=list(data[0]),lineterminator='\n');writer.writeheader();writer.writerows(data);w.close();tmp.replace(path)

def run(bank,index,group,scope,only=None):
    where,meta,x,test,truth,rows,val,vy=read(bank);tag=list(meta['annotations'])[index];c,draw=tag.split('_');observed=np.load(where/(tag+'.npy'))[rows]
    cfg=config(bank);torch.set_num_threads(3)
    methods={'base':('maxherding','uherding'),'published':('released_uherding','typiclust'),'test':('unit','flip','neighbor','permuted')}[group]
    dest=ROOT/bank/('native' if DEVICE=='cuda' else 'cpu_checks');dest.mkdir(exist_ok=True,parents=True);path=dest/f'{tag}_{group}.csv';r=list(csv.DictReader(path.open())) if path.exists() else []
    existing={(v['method'],int(v['budget'])) for v in r};cache={v['membership_key']:v for v in r}
    z=adapters.unit_features(x);zt=adapters.unit_features(test);seq={m:order(bank,where,meta,tag,m,rows,observed) for m in methods}
    assert all(v is not None for v in seq.values()), f'Incomplete orders: {bank}, {tag}, {group}'
    budgets=FOUR if scope=='four' else (*FOUR,*(b for b in range(100,1401,100) if b not in FOUR))
    for b in (only or budgets):
        for m,hist in seq.items():
            if hist is None or (m,b) in existing:continue
            ids=hist[:b];y=observed[ids];key=study.membership_key(rows[ids],y)
            if key in cache:out={k:cache[key][k] for k in ('mlp','epoch','prediction_sha256')}
            else:out=fit_one(x,test,truth,ids,y,val,vy,cfg,bank)
            nearest=np.empty(len(truth),dtype=int)
            for i in range(0,len(test),256):nearest[i:i+256]=ids[(zt[i:i+256]@z[ids].T).argmax(1)]
            result=dict(bank=bank,method=m,condition=c,draw=int(draw),seed=0,budget=b,annotation_sha256=meta['annotations'][tag],membership_key=key,test_count=len(test),one_nn=100*np.mean(observed[nearest]==truth),**out)
            r.append(result);cache[key]=result;records(path,r)
        print(bank,tag,group,b,len(r),flush=True)
    expected=sum(hist is not None for hist in seq.values());print('complete',group,expected,'available arms',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('index',type=int);p.add_argument('group');p.add_argument('scope');p.add_argument('--only',nargs='+',type=int);a=p.parse_args();run(a.bank,a.index,a.group,a.scope,a.only)
