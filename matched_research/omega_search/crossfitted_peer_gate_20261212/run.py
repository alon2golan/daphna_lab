"""Fixed two-expert threshold study on original and separately audited portable banks."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F
from gate import checks, estimate, fold_ids, percentiles

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent/'prototype_prior_diffusion_20261212'
sys.path[:0]=[str(ORIGINAL),str(ROOT.parent/'prototype_transfer_20261211'),str(ROOT.parent/'prototype_transfer_20261211/confirmation')]
DEVICE=torch.device(os.environ.get('PEER_GATE_DEVICE','cuda'))
import original as old
from prior import extend, shrink
from maxhead import membership, t, write_csv
import diffusion

PRIOR = (100,400,800,1400)


def digest(p):
    with p.open('rb') as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
        return h.hexdigest()


def csr(matrix):
    m=matrix.tocsr()
    return torch.sparse_csr_tensor(torch.tensor(m.indptr,dtype=torch.int32),torch.tensor(m.indices,dtype=torch.int32),
                                   torch.tensor(m.data,dtype=torch.float32),size=m.shape).to(DEVICE)


def new_graph(raw,queries):
    def unit(a):return F.normalize(torch.tensor(np.asarray(a),dtype=torch.float32,device=DEVICE),dim=1)
    z=unit(raw)
    scores,indices=diffusion.neighbors(z,z,True)
    ts,ti=diffusion.neighbors(z,unit(queries),False)
    n=len(raw);W=sparse.csr_matrix((scores.ravel(),(np.repeat(np.arange(n),50),indices.ravel())),shape=(n,n))
    assert not W.diagonal().any()
    train_readout=W.multiply(1/np.asarray(W.sum(1))).tocsr()
    W=W+W.T;d=np.asarray(W.sum(1)).ravel();ir=sparse.diags(1/np.sqrt(d));S=(ir@W@ir).tocsr()
    A=sparse.eye(n,format='csr',dtype=np.float32)-.99*S
    return csr(A),csr(S),csr(W@sparse.diags(1/d)),csr(train_readout),torch.from_numpy(ti).to(DEVICE),torch.from_numpy(ts/ts.sum(1,keepdims=True)).to(DEVICE)


def inputs(bank):
    if bank=='fresh_simclr':
        path=Path(os.environ.get('PEER_GATE_INPUTS',ROOT/'inputs')); info=json.loads((path/'manifest.json').read_text())
        assert digest(path/'manifest.json')==digest(ROOT/'portable_manifest.json')
        assert all(digest(path/name)==sha for name,sha in info['files'].items())
        clean=np.load(path/'train_targets.npy');human=np.load(path/'official_human.npy')
        np.testing.assert_array_equal(clean,np.load(path/'official_clean.npy'))
        np.testing.assert_array_equal(np.load(path/'observed_clean_0.npy'),clean)
        np.testing.assert_array_equal(np.load(path/'observed_cifar100n_0.npy'),human)
        assert digest(path/'official_human.npy')==t.HUMAN_SHA
        eligible=np.load(path/'eligible_rows.npy');order=np.load(path/'maxherding.npy');truth=np.load(path/'test_targets.npy')
        assert len(clean)==len(human)==50000 and len(eligible)==45000 and len(truth)==10000
        obs={c:np.load(path/f'observed_{c}_{draw}.npy')[eligible] for c,(draw,_) in info['cases'].items()}
        pins={c:h for c,(_,h) in info['cases'].items()}
        banks={m:tuple(np.load(path/f'{m}_{s}.npy',mmap_mode='r') for s in ('train','test')) for m in ('local','global')}
        mats=[csr(sparse.load_npz(path/name)) for name in ('graph.npz','symmetric.npz','column_normalized.npz','train_extension.npz')]
        with np.load(path/'test_nearest.npz') as f:graph=(*mats,torch.from_numpy(f['ids']).to(DEVICE),torch.from_numpy(f['weights']).to(DEVICE))
        fresh=ROOT.parent/'prototype_asymmetric_20261211/fresh_simclr'
        diff_file=ROOT/'fresh_diffusion.csv' if (ROOT/'fresh_diffusion.csv').exists() else fresh/'diffusion.csv'
        head_file=ROOT/'fresh_heads.csv' if (ROOT/'fresh_heads.csv').exists() else fresh/'accuracy.csv'
        with diff_file.open() as f:baseline={(r['condition'],int(r['budget'])):r for r in csv.DictReader(f)}
        with head_file.open() as f:head={(r['condition'],int(r['budget'])):r for r in csv.DictReader(f)}
    else:
        t.CASES=old.CASES
        raw,queries,samples,eligible,order,obs,pins=old.native_archive(bank)
        truth=samples['official_test'][1]
        banks,_=old.bank_geometry(bank)
        graph=new_graph(raw,queries)
        baseline=old.read_archive(bank,True); head=old.read_archive(bank,False)
    assert len(set(order))==len(order)==1400 and len(set(eligible))==len(eligible)
    banks={m:(train,test[:len(truth)]) for m,(train,test) in banks.items()}
    return banks,graph,truth,eligible,order,obs,pins,baseline,head


def labels(seed_ids,observed,n):
    classes,i,count=np.unique(observed[seed_ids],return_inverse=True,return_counts=True)
    src=torch.zeros((n,len(count)),device=DEVICE)
    src[torch.tensor(seed_ids,device=DEVICE),torch.tensor(i,device=DEVICE)]=torch.tensor(1/count[i],device=DEVICE,dtype=torch.float32)
    return classes,i,count,src


def scores_geometry(bank,ids,inverse,count):
    train,test=bank
    sums=np.zeros((len(count),train.shape[1]),dtype=np.float64)
    np.add.at(sums,inverse,train[ids])
    unit=sums/np.linalg.norm(sums,axis=1,keepdims=True)
    directions=torch.from_numpy(unit.T.copy()).to(DEVICE)
    return torch.as_tensor(np.asarray(train),device=DEVICE).to(torch.float64)@directions,torch.as_tensor(np.asarray(test),device=DEVICE).to(torch.float64)@directions


def summarize(scores):
    pair=scores.topk(2,dim=1).values
    return scores.argmax(1).cpu().numpy(),(pair[:,0]-pair[:,1]).cpu().numpy()


def id_to_pick(pred,classes):return classes[pred.argmax(1).cpu().numpy()]


def ext_train(solved,operator):
    return operator@F.normalize(solved.clamp_min(0),p=1,dim=1)


def test_extend(probs,idx,weights):
    return torch.cat([(probs[i]*w[:,:,None]).sum(1) for i,w in zip(idx.split(256),weights.split(256))])


def one(budget,case,bank,features,graph,order,observed,pin,truth,eligible,old_diff,old_heads,cs):
    A,S,column,train_ext,test_ix,test_w=graph
    ids=order[:budget];k=membership(eligible[ids],observed[ids]);assert k==old_diff['membership_key']==old_heads['membership_key']
    assert pin==old_diff['annotation_sha256']==old_heads['annotation_sha256']
    folds=fold_ids(eligible[ids]);assert set(folds)==set(range(5))
    split_indices=[ids[folds!=f] for f in range(5)]+[ids]
    bases=[labels(s,observed,len(eligible)) for s in split_indices]
    joined=torch.cat([z[3] for z in bases],dim=1)
    solved=diffusion.solve(A,joined);del joined
    parts=solved.split([len(z[0]) for z in bases],dim=1)
    held_score=np.zeros(budget);held_graph=np.full(budget,-1);held_proto=np.full(budget,-1)
    out={}
    for fold,(sub,base,field) in enumerate(zip(split_indices,bases,parts)):
        classes,inverse,counts,src=base
        field=field.contiguous();assert len(classes)>1
        train_g=ext_train(field,train_ext); gp,gm=summarize(train_g)
        all_local,query_local=scores_geometry(features['local'],sub,inverse,counts)
        pp,pm=summarize(all_local)
        if fold<5:
            positions=np.flatnonzero(folds==fold);assert not np.intersect1d(ids[positions],sub).size
            rows=ids[positions]
            held_score[positions]=percentiles(gm,gm[rows])-percentiles(pm,pm[rows])
            held_graph[positions]=classes[gp[rows]];held_proto[positions]=classes[pp[rows]]
            continue
        assert (held_graph>=0).all() and (held_proto>=0).all()
        cutoff,constant_graph,informative=estimate(held_score,held_graph,held_proto,observed[ids])
        full_g=extend(field,test_ix,test_w);gp2,gm2=summarize(full_g)
        pp2,pm2=summarize(query_local)
        test_score=percentiles(gm,gm2)-percentiles(pm,pm2)
        g,p=classes[gp2],classes[pp2]
        out.update(diffusion=g,local=p,gate=np.where(test_score>=cutoff,g,p),zero_gate=np.where(test_score>=0,g,p),
                   constant_gate=g if constant_graph else p)
        scale=np.sqrt(features['local'][0].shape[1]); query_soft=torch.softmax(query_local*scale,dim=1).float()
        out['local_post_blend']=id_to_pick((full_g+query_soft)/2,classes)
        full_global,query_global=scores_geometry(features['global'],sub,inverse,counts)
        out['global']=id_to_pick(query_global,classes)
        y=torch.zeros((len(eligible),1),dtype=torch.long);y[torch.from_numpy(ids),0]=torch.from_numpy(inverse)
        split=dict(train=torch.from_numpy(ids),valid=torch.zeros(0,dtype=torch.long),test=torch.zeros(0,dtype=torch.long))
        for geom,score in [('local',all_local),('global',full_global)]:
            probs=torch.softmax(score*scale,dim=1).float()
            prior=probs/probs.sum(0,keepdim=True)
            rhs=shrink(src,prior,torch.tensor(counts,dtype=torch.float32,device=DEVICE))
            out[geom+'_prior']=id_to_pick(extend(diffusion.solve(A,rhs),test_ix,test_w),classes)
            inp=probs.cpu()
            for cfg,mat,a1,a2,it in [('matched',S,.99,.99,20),('published',column,.87,.81,50)]:
                _,smoothed=cs(SimpleNamespace(y=y),inp,split,mat,a1,it,S,a2,it,train_only=True,device=DEVICE,display=False)
                out[geom+'_cs_'+cfg]=id_to_pick(extend(smoothed.to(DEVICE),test_ix,test_w),classes)
        stats=dict(cutoff=cutoff,constant_graph=constant_graph,oof_informative=informative,
                   oof_disagreements=int(np.sum(held_graph!=held_proto)),
                   oof_graph_correct=int(np.sum(held_graph==observed[ids])),oof_local_correct=int(np.sum(held_proto==observed[ids])),
                   oof_gate_correct=int(np.sum(np.where(held_score>=cutoff,held_graph,held_proto)==observed[ids])),
                   test_disagreements=int(np.sum(g!=p)),gate_graph_on_disagreements=int(np.sum((g!=p)&(test_score>=cutoff))),
                   graph_only_correct=int(np.sum((g==truth)&(p!=truth))),local_only_correct=int(np.sum((g!=truth)&(p==truth))))
    hits={name:pred==truth for name,pred in out.items()};accuracy={name:100*np.mean(h) for name,h in hits.items()}
    for m,source in [('global',old_heads),('local',old_heads),('diffusion',old_diff)]:
        np.testing.assert_allclose(accuracy[m],float(source.get(m,source.get('accuracy'))),rtol=0,atol=100/len(truth)+1e-6)
    record=dict(bank=bank,condition=case,budget=budget,seed=0,annotation_sha256=pin,membership_key=k,test_count=len(truth),**stats,**accuracy)
    return record,hits


@torch.inference_mode()
def run(bank,shard,shards,limit=None):
    checks();torch.backends.cuda.matmul.allow_tf32=False
    features,graph,truth,eligible,order,seen,pins,baseline,heads=inputs(bank)
    if DEVICE.type=='cpu':
        from study import authors_correct_and_smooth
        cs=authors_correct_and_smooth(); torch.set_num_threads(2)
    else: cs=old.authors()
    base=ROOT/('cpu_checks' if DEVICE.type=='cpu' else 'runs')/bank;base.mkdir(parents=True,exist_ok=True)
    hitsdir=base/'test_hits';hitsdir.mkdir(exist_ok=True)
    cases=list(seen)
    targets=(*PRIOR,*[b for b in range(100,1401,100) if b not in PRIOR]) if bank=='fresh_simclr' else PRIOR
    tasks=[(b,c) for b in targets for c in cases]
    dest=base/f'accuracy-{shard:02d}.csv';records=list(csv.DictReader(dest.open())) if dest.exists() else []
    prior_rows={(r['condition'],int(r['budget'])) for r in records}
    for j,(b,case) in enumerate(tasks):
        if limit is not None and len(records)>=limit:break
        if j%shards!=shard or (case,b) in prior_rows:continue
        row,hits=one(b,case,bank,features,graph,order,seen[case],pins[case],truth,eligible,baseline[case,b],heads[case,b],cs)
        pending=hitsdir/f'{case}-{b}.pending.npz';np.savez_compressed(pending,**{m:np.packbits(a) for m,a in hits.items()});pending.replace(hitsdir/f'{case}-{b}.npz')
        records.append(row);temp=dest.with_suffix('.pending');write_csv(temp,records);temp.replace(dest)
        if len(records)%5==0:print(bank,shard,len(records),'rows',flush=True)
    print('complete',bank,shard,len(records),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['fresh_simclr','byol','simclr','imagenet50']);p.add_argument('shard',type=int);p.add_argument('shards',type=int);p.add_argument('--limit',type=int);a=p.parse_args();run(a.bank,a.shard,a.shards,a.limit)
