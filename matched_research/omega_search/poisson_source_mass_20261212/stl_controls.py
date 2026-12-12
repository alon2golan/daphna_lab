"""Use the same published Iscen and Correct & Smooth controls on the added bank."""
import csv,importlib.util,sys

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F

from study import BUDGETS,FOUR,ROOT,frozen,membership,save_csv


def main(bank):
    parent=ROOT.parent/'prototype_prior_diffusion_20261212';sys.path.insert(0,str(parent))
    spec=importlib.util.spec_from_file_location('prior_replay',parent/'study.py');ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    raw,test,truth,rows,order,labels=frozen(bank,'maxherding');torch.set_num_threads(2)
    # Exact same pinned local/global feature transforms and stable nearest-13 ordering.
    ref.measure.transfer.ROOT=ref.measure.CACHE
    banks=ref.measure.transfer.original(False)['feature_banks'](raw,test,ref.measure.transfer.neighbors(raw))
    enc=F.normalize(torch.from_numpy(np.asarray(raw)),dim=1);tst=F.normalize(torch.from_numpy(np.asarray(test)),dim=1)
    vals,ids=ref.replay.diffusion.neighbors(enc,enc,True);tv,ti=ref.replay.diffusion.neighbors(enc,tst,False)
    n=len(enc);adj=sparse.csr_matrix((vals.ravel(),(np.repeat(np.arange(n),50),ids.ravel())),shape=(n,n));adj=adj+adj.T
    degree=np.asarray(adj.sum(1)).ravel();root=sparse.diags(1/np.sqrt(degree));sym=(root@adj@root).tocsr()
    col=ref.csr((adj@sparse.diags(1/degree)).tocsr());system=ref.csr((sparse.eye(n,format='csr',dtype=np.float32)-.99*sym).tocsr());sym=ref.csr(sym)
    ti,tw=torch.from_numpy(ti),torch.from_numpy(tv/tv.sum(1,keepdims=True));cs=ref.authors_correct_and_smooth()
    old_root=ROOT.parent/'prototype_stl10_20261211'/'authors_readouts';headchecks={}
    for f in old_root.glob('heads_*.csv'):
        for row in csv.DictReader(f.open()):headchecks[(row['membership_key'],row['method'])]=float(row['accuracy'])
    old_graph=ROOT.parent/'prototype_diffusion_control_20261211/stl10/accuracy.csv'
    graphchecks={row['membership_key']:float(row['accuracy']) for row in csv.DictReader(old_graph.open())}
    dest=ROOT/bank/'controls.csv';records=list(csv.DictReader(dest.open())) if dest.exists() else [];done={(int(r['budget']),r['condition']) for r in records}
    for b in (*FOUR,*(v for v in BUDGETS if v not in FOUR)):
        for case,(draw,pin,y) in labels.items():
            if (b,case) in done:continue
            hist=order[:b];obs=y[hist];classes,inv,counts=np.unique(obs,return_inverse=True,return_counts=True);key=membership(rows[hist],obs)
            entry=dict(bank=bank,draw=draw,condition=case,budget=b,seed=0,annotation_sha256=pin,membership_key=key,test_count=len(truth))
            seed=torch.zeros((n,len(classes)));seed[torch.from_numpy(hist),torch.from_numpy(inv)]=torch.tensor(1/counts[inv],dtype=torch.float32)
            def acc(f):return 100*np.mean(classes[f.argmax(1).numpy()]==truth)
            entry['diffusion']=acc(ref.extend(ref.replay.diffusion.solve(system,seed),ti,tw))
            if key in graphchecks:np.testing.assert_allclose(entry['diffusion'],graphchecks[key],atol=100/len(truth)+1e-6,rtol=0)
            all_labels=torch.zeros((n,1),dtype=torch.long);all_labels[torch.from_numpy(hist),0]=torch.from_numpy(inv)
            for name in ('local','global'):
                predictor,_,test_class=ref.prototype_probabilities(*banks[name],hist,counts,inv);entry[name]=100*np.mean(classes[test_class]==truth)
                if (key,name) in headchecks:np.testing.assert_allclose(entry[name],headchecks[key,name],atol=100/len(truth)+1e-6,rtol=0)
                for variant,mat,a1,a2,steps in [('matched',sym,.99,.99,20),('published',col,.87,.81,50)]:
                    posterior=ref.cs_output(cs,predictor,all_labels,hist,mat,a1,sym,a2,steps)
                    entry[f'{name}_cs_{variant}']=acc(ref.extend(posterior,ti,tw))
            records.append(entry);save_csv(dest,records)
        print(bank,b,len(records),flush=True)


if __name__=='__main__':main(sys.argv[1])
