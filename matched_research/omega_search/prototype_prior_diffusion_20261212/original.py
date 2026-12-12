"""Four-budget exploratory transfer using the source banks on Phoenix."""
import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F


def progress(sequence, *, disable):
    assert disable, "The cluster comparison uses disabled progress bars"
    return sequence

from prior import extend, prototype_probabilities, shrink

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
MAX = P / 'prototype_maxherding_20261211'
ASYM = P / 'prototype_asymmetric_20261211'
GRAPH = P / 'prototype_diffusion_control_20261211'
sys.path[:0] = [str(GRAPH), str(MAX)]
import diffusion
from maxhead import PROTO, membership, native_archive, t, write_csv

BUDGETS = (100, 400, 800, 1400)
CASES = ('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')


def read_archive(bank, graph):
    all_rows = {}
    for source in ([GRAPH/bank, ASYM/'diffusion'/bank] if graph else [MAX/bank, ASYM/bank]):
        with (source/'accuracy.csv').open() as f:
            for row in csv.DictReader(f):
                key = row['condition'], int(row['budget'])
                if key[1] not in BUDGETS or row.get('draw','0') != '0' or row.get('sample','official_test') != 'official_test':
                    continue
                if key in all_rows:
                    assert row['membership_key'] == all_rows[key]['membership_key']
                all_rows[key] = row
    return all_rows


def authors():
    path = ROOT/'authors/outcome_correlation.py'
    assert t.sha(path) == 'b34528d8a571beb16385035c99c7957e351e0a6ed201ba463d03f5415eefa22e'
    code = path.read_text()
    names = {'pre_residual_correlation','pre_outcome_correlation','general_outcome_correlation','double_correlation_autoscale'}
    ns = dict(torch=torch,F=F,tqdm=progress)
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.get_source_segment(code,node), str(path),'exec'),ns)
    return ns['double_correlation_autoscale']


def tensors(train,test,dev):
    unit = lambda x: F.normalize(torch.tensor(np.asarray(x), dtype=torch.float32, device=dev), dim=1)
    z = unit(train)
    values, ids = diffusion.neighbors(z,z,True)
    ts, neighbors = diffusion.neighbors(z,unit(test),False)
    n=len(train)
    w=sparse.csr_matrix((values.ravel(),(np.repeat(np.arange(n),ids.shape[1]),ids.ravel())),shape=(n,n))
    w=w+w.T
    d=np.asarray(w.sum(axis=1)).ravel()
    root=sparse.diags(1/np.sqrt(d))
    sym=(root@w@root).tocsr()
    mat=(sparse.eye(n,format='csr',dtype=np.float32)-.99*sym).tocsr()
    col=(w@sparse.diags(1/d)).tocsr()
    def csr(m):
        return torch.sparse_csr_tensor(torch.tensor(m.indptr,dtype=torch.int32),torch.tensor(m.indices,dtype=torch.int32),
                                       torch.from_numpy(m.data),size=m.shape).to(dev)
    return csr(mat),csr(sym),csr(col),torch.from_numpy(neighbors).to(dev),torch.from_numpy(ts/ts.sum(1,keepdims=True)).to(dev)


def bank_geometry(bank):
    folder=MAX/bank/'geometry' if bank=='imagenet50' else PROTO/'confirmation'/bank/'geometry'
    manifest=t.read(folder/'manifest.json')
    for name,sha in manifest['files'].items():
        assert t.sha(folder/name) == sha
    banks={m:tuple(np.load(folder/f'{m}_{p}.npy',mmap_mode='r') for p in ('train','test')) for m in ('global','local')}
    return banks, t.sha(folder/'manifest.json')


@torch.inference_mode()
def run(bank):
    torch.backends.cuda.matmul.allow_tf32 = False
    dev=torch.device('cuda')
    t.CASES=CASES
    raw,test,samples,eligible,order,seen,hashes=native_archive(bank)
    truth=samples['official_test'][1]
    banks,pin=bank_geometry(bank)
    previous=read_archive(bank,True)
    heads=read_archive(bank,False)
    assert ('cifar100n' in seen) == (bank!='imagenet50')
    assert len(order)==len(np.unique(order))==1400 and all(len(arr[0])==len(raw) for arr in banks.values())
    assert len(test)==len(truth)
    mat,sym,col,test_ids,test_w=tensors(raw,test,dev)
    cs=authors()
    target=ROOT/'original'/bank
    target.mkdir(parents=True,exist_ok=True)
    (target/'audit.json').write_text(json.dumps(dict(bank=bank,geometry_manifest_sha256=pin,train=len(raw),test=len(truth),
          global_order=hashlib.sha256(eligible[order].astype('<i8').tobytes()).hexdigest(),annotations=hashes,
          original=(bank!='imagenet50' or len(raw)==57847),device=torch.cuda.get_device_name()),indent=2)+'\n')
    destination=target/'accuracy.csv'
    records=list(csv.DictReader(destination.open())) if destination.exists() else []
    done={(r['condition'],int(r['budget'])) for r in records}
    for budget in BUDGETS:
        for case,labels in seen.items():
            if (case,budget) in done:
                continue
            ids=order[:budget]
            observed=labels[ids]
            classes,inv,n=np.unique(observed,return_inverse=True,return_counts=True)
            freeze=previous[case,budget]; head=heads[case,budget]
            key=membership(eligible[ids],observed)
            assert head['membership_key']==freeze['membership_key']==key and head['annotation_sha256']==freeze['annotation_sha256']==hashes[case]
            src=torch.zeros((len(raw),len(n)),device=dev)
            src[torch.from_numpy(ids).to(dev),torch.from_numpy(inv).to(dev)]=torch.tensor(1/n[inv],dtype=torch.float32,device=dev)
            counts=torch.tensor(n,dtype=torch.float32,device=dev)
            def infer(rhs):
                return extend(diffusion.solve(mat,rhs),test_ids,test_w)
            def accuracy(p):
                return 100*np.mean(classes[p.argmax(1).cpu().numpy()]==truth)
            graph=infer(src)
            row=dict(bank=bank,budget=budget,seed=0,condition=case,annotation_sha256=hashes[case],membership_key=key,
                     test_count=len(truth),diffusion=accuracy(graph),archived_diffusion=float(freeze['accuracy']))
            np.testing.assert_allclose(row['diffusion'],row['archived_diffusion'],rtol=0,atol=100/len(truth)+1.e-6)
            row['uniform_prior']=accuracy(infer(shrink(src,1/len(raw),counts)))
            y=torch.zeros((len(raw),1),dtype=torch.long)
            y[torch.from_numpy(ids),0]=torch.from_numpy(inv)
            split=dict(train=torch.from_numpy(ids),valid=torch.zeros(0,dtype=torch.long),test=torch.zeros(0,dtype=torch.long))
            for name,(train,queries) in banks.items():
                base,query,pred=prototype_probabilities(train,queries[:len(truth)],ids,n,inv)
                direct=100*np.mean(classes[pred]==truth)
                np.testing.assert_allclose(direct,float(head[name]),atol=100/len(truth)+1e-6,rtol=0)
                prior=base.to(dev)
                prior=prior/prior.sum(0,keepdim=True)
                row[name]=direct
                row[name+'_prior']=accuracy(infer(shrink(src,prior,counts)))
                row[name+'_post_blend']=accuracy((graph+query.to(dev))/2)
                for config,a1,alpha1,alpha2,steps in [('matched',sym,.99,.99,20),('published',col,.87,.81,50)]:
                    _,smoothed=cs(SimpleNamespace(y=y),base,split,a1,alpha1,steps,sym,alpha2,steps,train_only=True,device=dev,display=False)
                    row[name+'_cs_'+config]=accuracy(extend(smoothed.to(dev),test_ids,test_w))
                if name=='global':
                    row['pooled_count']=accuracy(infer(shrink(src,prior,float(np.mean(n)))))
                    row['half']=accuracy(infer((src+prior)/2))
                    row['prior_only']=accuracy(infer(prior))
            records.append(row)
            pending=destination.with_suffix('.tmp')
            write_csv(pending,records)
            pending.replace(destination)
        print(bank,budget,len(records),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
