"""Same released inductive graph classifier on local STL and independent SimCLR draws."""
import ast
import csv
import json
from pathlib import Path
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
import torch
from bank_io import ROOT,P,bank_inputs,membership,sha
from scatter import CORE


def run(bank):
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    src=P/'prototype_diffusion_control_20261211/diffusion.py'
    assert sha(src)=='e2eeefe69a016971639c63205d8781ed3067b10980df70acf4b364f435869c74'
    ns=dict(torch=torch,np=np,sp=sp)
    code=src.read_text()
    for fn in ast.parse(code).body:
        if isinstance(fn,ast.FunctionDef) and fn.name in ['neighbors','graph','solve']:
            exec(compile(ast.get_source_segment(code,fn),str(src),'exec'),ns)
    raw,test,truth,eligible,seq,observed,_,_=bank_inputs(bank)
    if bank in ['stl10_local','recovered_byol']:
        z=torch.nn.functional.normalize(torch.tensor(np.asarray(raw)),dim=1)
        test_unit=torch.nn.functional.normalize(torch.tensor(np.asarray(test)),dim=1)
        matrix=ns['graph'](*ns['neighbors'](z,z,True));values,ids=ns['neighbors'](z,test_unit,False)
        weights=values/values.sum(1,keepdims=True)
        cases=[(case.split('_draw')[0],draw,pin,labels) for case,(draw,pin,labels) in observed.items()]
    else:
        archive=P/'prototype_asymmetric_20261211/fresh_simclr'
        cert=json.loads((archive/'diffusion_graph.json').read_text());source=Path('/private/tmp/asym-prototype-full-simclr-20261212')
        assert cert['code']==sha(src) and all(sha(source/f)==v for f,v in cert['files'].items())
        matrix=sp.load_npz(source/'graph.npz')
        with np.load(source/'test_nearest.npz') as n:ids,weights=n['ids'],n['weights']
        from replication import inputs,DRAWS
        cases=[]
        for draw in DRAWS:
            for case in ('sym20','sym30','sym40','sym50'):
                pin,labels,_=inputs(draw,case,eligible);cases.append((case,draw,pin,labels))
    sparse=torch.sparse_csr_tensor(torch.as_tensor(matrix.indptr,dtype=torch.int32),torch.as_tensor(matrix.indices,dtype=torch.int32),
            torch.from_numpy(matrix.data),size=matrix.shape)
    ids,weights=torch.from_numpy(ids),torch.from_numpy(weights)
    dest=ROOT/bank/'diffusion_checks.csv'
    old=list(csv.DictReader(dest.open())) if dest.exists() else []
    done={(r['condition'],int(r['draw']),int(r['budget'])) for r in old}
    for case,draw,pin,labels in cases:
        for b in CORE:
            if (case,draw,b) in done:continue
            index=seq[:b];y=labels[index];classes,inv,counts=np.unique(y,return_inverse=True,return_counts=True)
            source=torch.zeros((len(raw),len(classes)));source[torch.from_numpy(index),torch.from_numpy(inv)]=torch.from_numpy((1/counts[inv]).astype('float32'))
            sol=ns['solve'](sparse,source)
            if not old:
                ref=cg(matrix.astype(np.float64),source[:,0].numpy().astype(np.float64),maxiter=20,rtol=1e-6)[0]
                np.testing.assert_allclose(ref,sol[:,0],rtol=3e-4,atol=3e-6)
            probs=torch.nn.functional.normalize(torch.clamp_min(sol,0),p=1,dim=1)
            pred=classes[torch.cat([(probs[i]*w[:,:,None]).sum(1).argmax(1) for i,w in zip(ids.split(256),weights.split(256))]).numpy()]
            old.append(dict(bank=bank,condition=case,draw=draw,budget=b,seed=0,annotation_sha256=pin,
                membership_key=membership(eligible[index],y),test_count=len(truth),accuracy=100*np.mean(pred==truth)))
            temp=dest.with_suffix('.pending')
            with temp.open('w',newline='') as fh:
                writer=csv.DictWriter(fh,fieldnames=list(old[0]),lineterminator='\n');writer.writeheader();writer.writerows(old)
            temp.replace(dest)
        print(bank,draw,case,'verified',flush=True)


if __name__=='__main__':run(sys.argv[1])
