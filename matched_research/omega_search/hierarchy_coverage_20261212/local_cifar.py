"""Independent local CIFAR bank/draw, when sealed Phoenix inputs are unavailable."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from hierarchy import tree
from acquire import BUDGETS, HERE, trajectory, digest

PRIOR=HERE.parent/'relative_density_weight_20261212'
sys.path.insert(0,str(PRIOR))
from orders import DATA,FULL,PREVIOUS,sha

OUT=HERE/'local_cifar'


def setup():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((FULL/'manifest.json').read_text())
    inputs=DATA/'eligible.npy'
    assert sha(inputs)==manifest['files']['eligible']
    parts,info=tree(np.load(inputs))
    target=OUT/'tree.npz'
    np.savez_compressed(OUT/'tree.tmp.npz',**parts);(OUT/'tree.tmp.npz').replace(target)
    print('tree complete',info,flush=True)
    (OUT/'tree.json').write_text(json.dumps(dict(features=sha(inputs),eligible=45000,splits=info,tree_sha256=sha(target)),indent=2)+'\n')


def orders(parent):
    sys.path.insert(0,str(FULL))
    import geometry
    k,balls,*_=geometry.raw_geometry()
    if parent=='probcover':k=balls
    with np.load(OUT/'tree.npz') as f: t=dict(f)
    ref_path=DATA/'orders'/(parent+'.npy');ref=np.load(ref_path)
    h,_=trajectory(k,t,100,'unit',parent)
    np.testing.assert_array_equal(h,ref)
    np.save(OUT/(parent+'_parent.npy'),h)
    proof=dict(unit_replay=1400,parent_sha256=sha(ref_path),arms={})
    values={}
    for m in ('multi','single'):
        h,check=trajectory(k,t,100,m,parent);name=m+'_'+parent
        assert h[0]==ref[0] and len(np.unique(h))==1400
        np.save(OUT/(name+'.npy'),h)
        values[m]=h
        proof['arms'][name]=dict(order_sha256=sha(OUT/(name+'.npy')),same_history=check,
            overlap_parent={b:int(len(np.intersect1d(h[:b],ref[:b]))) for b in BUDGETS})
    np.testing.assert_array_equal(values['multi'][:100],values['single'][:100])
    proof['overlap_multi_single']={b:int(len(np.intersect1d(values['multi'][:b],values['single'][:b]))) for b in BUDGETS}
    (OUT/(parent+'_audit.json')).write_text(json.dumps(proof,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action');a=p.parse_args()
    if a.action=='tree':setup()
    else:orders(a.action)
