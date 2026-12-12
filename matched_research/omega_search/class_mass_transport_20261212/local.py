"""Fresh CIFAR draw, actual all-eligible classifier margins and matched stock selectors."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy import sparse

from mass_projection import ARMS,check,digest,native_posterior,project

HERE=Path(__file__).resolve().parent
ROOT=HERE/'fresh_simclr'
sys.path.insert(0,str(HERE.parent/'prototype_jackknife_20261212'))
from orders import DATA,FULL,checked_inputs,gaussian_batch,publish
sys.path.insert(0,str(FULL))
from evaluate_full import native,config


def run(cases):
    check()
    work=Path(tempfile.gettempdir())/'class-mass-transport-local-20261212'
    work.mkdir(exist_ok=True)
    (ROOT/'orders').mkdir(parents=True,exist_ok=True)
    (ROOT/'receipts').mkdir(exist_ok=True)
    rows,inputs=checked_inputs()
    raw=np.load(DATA/'eligible.npy');unit=native.norm(raw);cfg=config()
    raw_p=native_posterior(native.evaluate,cpu=True)
    kernel=np.load(DATA/'kernel.npy',mmap_mode='r')
    edges=sparse.load_npz(DATA/'unit_positive_edges.npz')
    first=np.load(DATA/'orders/maxherding.npy')[:100]
    for case in cases:
        draw,pin,labels=inputs[case]
        parent=np.load(DATA/'orders'/f'uherding_{case}_{draw}.npy')
        np.testing.assert_array_equal(first,parent[:100])
        for arm in ARMS:
            path=ROOT/'orders'/f'{case}_{arm}.npz'
            selected=first.copy()
            if path.exists():
                with np.load(path) as data:
                    selected=data['local']
                    np.testing.assert_array_equal(rows[selected],data['rows'])
                    np.testing.assert_array_equal(labels[selected],data['known'])
            covered=np.zeros(len(rows))
            for k in range(0,len(selected),20):
                np.maximum(covered,kernel[selected[k:k+20]].max(0),out=covered)
            publish(path,selected,rows,labels)
            while len(selected)<1400:
                b=len(selected)
                history=digest(np.r_[rows[selected],labels[selected]].astype('<i8'))
                cold=work/f'{case}_{history}.npy'
                rec=work/f'{case}_{history}.json'
                if b==100 and cold.exists() and rec.exists():
                    p=np.load(cold,mmap_mode='r')
                    old=native.study.margin_weights(p);info=json.loads(rec.read_text())
                else:
                    with tempfile.TemporaryDirectory(dir=work) as scratch:
                        p,old,info=raw_p(raw,unit,selected,labels[selected],cfg,Path(scratch)/'probe')
                    if b==100:
                        np.save(cold,p)
                        rec.write_text(json.dumps({'temperature':float(info['temperature'])}))
                q,meta=project(p,arm)
                new=native.study.margin_weights(q)
                same_history=np.asarray(gaussian_batch(edges,covered.copy(),selected,old,100))
                if b==100:
                    np.testing.assert_array_equal(same_history,parent[100:200])
                added=np.asarray(gaussian_batch(edges,covered,selected,new,100))
                assert len(np.unique(added))==100 and not np.isin(added,selected).any()
                selected=np.r_[selected,added]
                meta.update(bank='fresh_simclr',arm=arm,case=case,previous_budget=b,draw=draw,annotation_sha256=pin,
                    original_weight_sha256=digest(old),weight_sha256=digest(new),mean_abs_weight_change=float(np.abs(new-old).mean()),
                    shared_with_same_history_raw=len(np.intersect1d(added,same_history)),shared_with_parent=len(np.intersect1d(selected,parent[:len(selected)])),
                    temperature=float(info['temperature']),ordered_parent_check=bool(np.array_equal(added,parent[b:b+100])))
                (ROOT/'receipts'/f'{case}_{arm}_{b}.json').write_text(json.dumps(meta)+'\n')
                publish(path,selected,rows,labels)
                print(case,arm,len(selected),flush=True)


if __name__=='__main__':run(sys.argv[1:])
