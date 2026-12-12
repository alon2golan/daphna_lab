"""Score only the fixed MaxHerding labels under the candidate and preregistered comparators."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from bank_io import ROOT,P,bank_inputs,cache,digest,membership
from scatter import ARMS,CASES,CORE,blend,discriminants,fractional,prototypes,selfcheck,trace_unit,within


def older(bank):
    sources=[]
    if bank=='fresh_simclr':sources=[P/'prototype_asymmetric_20261211/fresh_simclr/accuracy.csv']
    else:sources=[P/m/bank/'accuracy.csv' for m in ['prototype_maxherding_20261211','prototype_asymmetric_20261211']]
    result={}
    for f in sources:
        with f.open() as h:
            for r in csv.DictReader(h):
                if r.get('sample','official_test')=='official_test' and r.get('draw','0')=='0' or bank=='fresh_simclr':
                    result[r['condition'],int(r['budget'])]=r
    return result


def stored(bank):
    if bank in ['stl10_local','recovered_byol']:src=cache(bank)
    elif bank=='fresh_simclr':src=Path('/private/tmp/prototype-prior-diffusion-20261212')
    elif bank=='imagenet50':src=P/'prototype_maxherding_20261211'/bank/'geometry'
    else:src=P/'prototype_transfer_20261211/confirmation'/bank/'geometry'
    return {k:tuple(np.load(src/f'{k}_{s}.npy',mmap_mode='r') for s in ('train','test')) for k in ['local','global']}


def run(bank,case,stage,replicate=None):
    assert selfcheck()
    raw,test,truth,eligible,order,observed,stock,_=bank_inputs(bank)
    directory=ROOT/bank;folder=cache(bank);geometry=json.loads((directory/'geometry.json').read_text())
    assert digest(eligible[order].astype('<i8'))==geometry['global_order_hash']
    draw,pin,y=observed[case]
    assert geometry['annotation_hashes'][case]==pin
    with np.load(folder/'cov.npz') as z:
        local,global_cov,mu=z['local_cov'],z['global_cov'],z['mu']
    assert digest(local)==geometry['local_matrix'] and digest(global_cov)==geometry['global_matrix']
    local=trace_unit(local);global_prior=trace_unit(global_cov)
    z_order=np.load(folder/'z_order.npy');ts=np.load(folder/'test_unit.npy');d=z_order.shape[1]
    banks=stored(bank)
    raw_mean=raw.mean(axis=0); banks['simple']=(stock['unit'](raw[order]-raw_mean),stock['unit'](test-raw_mean))
    history={} if bank in ['stl10_local','recovered_byol'] else older(bank)
    if replicate:
        if bank=='fresh_simclr':
            from replication import inputs as followup
            pin,y,comparison=followup(replicate,case,eligible)
        else:
            from bank_io import sha
            src=P/'prototype_maxherding_20261211/confirmation'/str(replicate)/bank
            meta=json.loads((src/'manifest.json').read_text());pin=meta['annotations'][case]
            path=Path(meta['noise_paths'][case]);assert sha(path)==pin
            y=np.load(path)[eligible]
            comparison={int(v['budget']):v for v in csv.DictReader((src/'readouts.csv').open()) if v['condition']==case}
        draw=replicate
        directory=directory/'replication'/str(replicate);directory.mkdir(parents=True,exist_ok=True)
    for b in (CORE if stage=='screen' else tuple(v for v in range(100,1401,100) if v not in CORE)):
        cell=directory/'cells'/f'{case}-{b}.json';cell.parent.mkdir(exist_ok=True)
        if cell.exists() and cell.with_suffix('.npz').exists():continue
        ids=order[:b];xs=z_order[:b];ys=y[ids];classes=np.unique(ys);key=membership(eligible[ids],ys)
        archive=None if bank in ['stl10_local','recovered_byol'] else (comparison[b] if replicate else history[case,b])
        if archive is not None:
            assert archive['annotation_sha256']==pin
            if not replicate or bank!='fresh_simclr':assert archive['membership_key']==key
        preds={k:stock['predict'](*banks[k],ids,ys) for k in ['local','global']}
        preds['simple']=prototypes(banks['simple'][0][:b],banks['simple'][1],ys,True)
        for m in ('local','global','simple'):
            if archive is not None:
                pct=100*np.mean(preds[m]==truth);target=float(archive.get(m+'_overall',archive[m]))
                if not replicate or bank!='fresh_simclr':assert abs(target-pct)<1e-5,(bank,case,b,m,pct,target)
        _,_,_,sup,nu=within(xs,ys)
        changed=np.random.default_rng(2026121215).permutation(ys)
        _,_,_,shuff,shuff_n=within(xs,changed);assert shuff_n==nu
        np.testing.assert_array_equal(np.unique(ys,return_counts=True)[1],np.unique(changed,return_counts=True)[1])
        info={}
        for arm,ref,s in [('within_local','local',sup),('within_global','global',sup),('shuffled_local','local',shuff)]:
            prior=local if ref=='local' else global_prior
            if s is None:preds[arm]=preds[ref].copy()
            else:
                candidate=blend(prior,s,nu)
                xt,yt=fractional(candidate,global_cov,mu,xs,ts)
                preds[arm]=prototypes(xt,yt,ys)
            info[arm]=dict(predictions_changed_vs_parent=int(np.count_nonzero(preds[arm]!=preds[ref])),
                           scatter_to_prior_relative_frobenius=float(np.linalg.norm(s-prior)/np.linalg.norm(prior)) if s is not None else 0.)
        lda,rda,lw=discriminants(xs.astype(np.float64),ts,ys)
        preds['lda_ledoit_wolf']=lda;preds['ridge_rda']=rda
        replay={}
        if b==100 and case=='clean':
            for method,prior in [('local',local),('global',global_prior)]:
                a,t=fractional(prior,global_cov,mu,xs,ts)
                diff=int(np.count_nonzero(prototypes(a,t,ys)!=preds[method]));assert diff<=1,(bank,method,diff)
                replay[method]=diff
        assert set(preds)==set(ARMS) and all(np.isin(q,classes).all() for q in preds.values())
        evidence=dict(bank=bank,condition=case.split('_draw')[0],draw=draw,seed=0,budget=b,dimension=d,number_classes=len(classes),
             nu=nu,fraction_observed=nu/(d+nu),annotation_sha256=pin,membership_key=key,test_count=len(truth),
             archived_feature_membership_matches=None if archive is None else bool(archive['membership_key']==key),
             archived_parent_accuracy={} if archive is None else {m:float(archive.get(m+'_overall',archive[m])) for m in ['local','global','simple']},
             ledoit_wolf_fraction=lw,accuracy={m:100*float(np.mean(v==truth)) for m,v in preds.items()},
             mechanism=info,local_global_replay_differences=replay)
        temp=cell.with_suffix('.tmp.npz');np.savez_compressed(temp,**{m:v.astype(np.int16) for m,v in preds.items()});temp.replace(cell.with_suffix('.npz'))
        temp=cell.with_suffix('.tmp');temp.write_text(json.dumps(evidence,indent=2)+'\n');temp.replace(cell)
        print(bank,case,b,'local',round(evidence['accuracy']['local'],2),'candidate',round(evidence['accuracy']['within_local'],2),flush=True)


if __name__=='__main__':
    stage,bank,slot=sys.argv[1:4]
    replicate=int(sys.argv[4]) if len(sys.argv)>4 else None
    cases=CASES[:-1] if bank=='imagenet50' else CASES
    if bank=='recovered_byol':cases=('clean','cifar100n')
    if bank=='stl10_local':cases=('clean',*[f'sym{r}_draw{d}' for d in [21,22] for r in [20,30,40,50]])
    if stage=='confirmation':
        code=int(slot);replicate=(2026121201,2026121202)[code//4];slot=str(code%4);stage='screen'
    if replicate:cases=('sym20','sym30','sym40','sym50')
    if slot=='all':
        for case in cases:run(bank,case,stage,replicate)
    else:run(bank,cases[int(slot)],stage,replicate)
