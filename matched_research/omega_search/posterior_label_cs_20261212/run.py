import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from posterior import class_probabilities, label_evidence, predict, soft_author

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/'prototype_prior_diffusion_20261212'
sys.path.insert(0,str(PREVIOUS))
from prior import extend

CASES = ('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
CHECK = (100,400,800,1400)


def archive_results(path):
    with path.open() as f:
        return {(r['condition'],int(r['budget'])):r for r in csv.DictReader(f)}


def fresh_data():
    import study
    from scipy import sparse
    m = study.measure
    raw, raw_test, truth, elig, order, cases = m.inputs()
    pins = json.loads((PREVIOUS/'inputs.json').read_text())['cache_files']
    def cache(name):
        p=study.CACHE/name
        assert m.digest(p)==pins[name]
        if p.suffix=='.npz':
            return study.csr(sparse.load_npz(p))
        return np.load(p,mmap_mode='r')
    _, neigh, weights = study.replay.graph_inputs(raw,raw_test)
    controls=archive_results(PREVIOUS/'cs.csv')
    return (cache('global_train.npy'),truth,elig,order,cases,cache('column_normalized.npz'),cache('symmetric.npz'),
            torch.from_numpy(neigh),torch.from_numpy(weights),controls,'cs_published',study.authors_correct_and_smooth(),m.membership,'cpu')


def original_data(bank):
    import original
    original.t.CASES = CASES
    raw,test,samples,elig,order,observed,hashes = original.native_archive(bank)
    truth=samples['official_test'][1]
    cases={case:(0,hashes[case],obs) for case,obs in observed.items()}
    banks,_=original.bank_geometry(bank)
    dev=torch.device('cuda')
    _,sym,col,nearest,weights=original.tensors(raw,test,dev)
    controls=archive_results(PREVIOUS/'original'/bank/'accuracy.csv')
    return (banks['global'][0],truth,elig,order,cases,col,sym,nearest,weights,controls,
            'global_cs_published',original.authors(),original.membership,dev)


def checkpoint(file, records):
    temp=file.with_suffix('.pending')
    with temp.open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        out.writeheader();out.writerows(records)
    temp.replace(file)


@torch.inference_mode()
def run(bank):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    (train,truth,eligible,order,cases,col,sym,neigh,weights,controls,field,parent,membership,dev)=(
        fresh_data() if bank=='fresh_simclr' else original_data(bank))
    posterior_parent=soft_author(parent)
    classes_total=50 if bank=='imagenet50' else 100
    assert set(cases)==set(CASES[:-1] if bank=='imagenet50' else CASES)
    folder=ROOT/bank;folder.mkdir(exist_ok=True)
    output=folder/'accuracy.csv'
    records=list(csv.DictReader(output.open())) if output.is_file() else []
    done={(r['condition'],int(r['budget'])) for r in records}
    for b in CHECK:
        ids=order[:b]
        assert len(np.unique(ids))==b
        for case in cases:
            if (case,b) in done:continue
            draw,annotation,labels=cases[case]
            yy=labels[ids]
            classes,inv=np.unique(yy,return_inverse=True)
            key=membership(eligible[ids],yy)
            ref=controls[case,b]
            assert ref['membership_key']==key and ref['annotation_sha256']==annotation
            hard,posterior,uniform,rate,use=label_evidence(train[ids],inv,classes_total)
            def inference(fn,base,evidence):
                s=predict(fn,base,ids,evidence,col,sym,dev)
                probs=extend(s.to(dev),neigh,weights)
                assert torch.isfinite(probs).all()
                return classes[probs.argmax(1).cpu().numpy()]
            raw=class_probabilities(train,ids,hard)
            parent_y=inference(parent,raw,inv)
            original_acc=100*np.mean(parent_y==truth)
            np.testing.assert_allclose(original_acc,float(ref[field]),rtol=0,atol=100/len(truth)+1e-6)
            if not records:
                np.testing.assert_array_equal(parent_y,inference(posterior_parent,raw,hard))
            labels_kept=posterior[np.arange(b),inv]
            row=dict(bank=bank,condition=case,budget=b,draw=draw,seed=0,annotation_sha256=annotation,
                     membership_key=key,test_count=len(truth),parent=original_acc,archived_parent=float(ref[field]),
                     estimated_flip=rate,eligible_for_loo=use,mean_label_mass=float(labels_kept.mean()),
                     active_changed=int(np.sum(np.argmax(posterior,1)!=inv)))
            if np.array_equal(posterior,hard):
                outputs={m:parent_y for m in ('posterior','mean_only','seed_only','uniform')}
            else:
                soft_base=class_probabilities(train,ids,posterior)
                outputs=dict(posterior=inference(posterior_parent,soft_base,posterior),
                             mean_only=inference(parent,soft_base,inv),seed_only=inference(posterior_parent,raw,posterior),
                             uniform=inference(posterior_parent,class_probabilities(train,ids,uniform),uniform))
            for m,pred_y in outputs.items():
                row[m]=100*np.mean(pred_y==truth)
                row[m+'_prediction_sha256']=hashlib.sha256(pred_y.astype('<i2').tobytes()).hexdigest()
            records.append(row);checkpoint(output,records)
            print(bank,case,b,round(rate,3),round(original_acc,2),round(row['posterior']-original_acc,3),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
