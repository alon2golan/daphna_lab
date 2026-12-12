"""Replay unit MaxHerding and change just the vector of votes on the raw kernel."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
LIB=HERE.parent
BASE=LIB/'graph_variance_weight_20261211'
METHODS=('neighbor_signal','neighbor_global','self_signal')


def verify(path,pin):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pin,path


def acquire(bank):
    verify(BASE/'order.py','752b974843b4e208c06fd8486d7a0e489b62f3766a3f4418e53ab2d32917961c')
    verify(BASE/'selector.py','21a1dfb0995d51b1ef964982d98e0d4d760fa99c6c334218f4320d7d7d367d32')
    sys.path.insert(0,str(BASE))
    from order import raw_inputs
    from selector import greedy_trajectory
    out=HERE/bank
    (out/'orders').mkdir(exist_ok=True)
    proof=json.loads((out/'features.json').read_text())
    native=json.loads((BASE/bank/'evaluation_manifest.json').read_text())
    verify(out/'weights.npz',proof['weights_sha256'])
    kernel,_,rows,ref,_,meta=raw_inputs(bank)
    assert native['feature_sha256']==proof['feature_sha256']
    assert proof['eligible_sha256']==native['eligible_sha256']==meta['eligible_sha256']
    assert proof['n']==len(rows)==len(kernel)
    ref=ref[:1400]
    meta.pop('radius')
    meta.update(arms={},weight_proof=proof)
    with np.load(out/'weights.npz') as values:
        assert set(values.files)==set(METHODS)
        for name in ('unit_max',*METHODS):
            w=np.ones(len(rows)) if name=='unit_max' else values[name]
            assert w.shape==(len(rows),) and np.isfinite(w).all() and min(w)>=0
            np.testing.assert_allclose(w.mean(),1.,rtol=0,atol=1e-12)
            picks=greedy_trajectory(kernel,lambda selected:w,1400)
            if name=='unit_max':
                np.testing.assert_array_equal(picks,ref)
            assert len(picks)==len(set(picks))==1400 and picks.min()>=0 and picks.max()<len(rows)
            selected=rows[picks]
            np.savez_compressed(out/'orders'/(name+'.npz'),local=picks,rows=selected)
            trace=[dict(budget=b,different=len(set(picks[:b])-set(ref[:b]))) for b in range(100,1401,100)]
            meta['arms'][name]=dict(unit_replay=1400,trace=trace,
                    order_sha256=hashlib.sha256(selected.astype('<i8').tobytes()).hexdigest())
            print(bank,name,trace[0],trace[-1],flush=True)
    (out/'order_audit.json').write_text(json.dumps(meta,indent=2)+'\n')


def evaluate(stage,bank,index):
    verify(BASE/"evaluate.py", "9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a")
    helper = LIB/"provisional_agreement_20261212"
    verify(helper/"measure.py","c91edaba1ae624235a4e9008f265d4131993537699a8024acbd82f2766e3b6d5")
    sys.path.insert(0,str(helper))
    import measure
    measure.ROOT,measure.METHODS = HERE,METHODS
    evaluator = measure.load_evaluator()
    if stage == "prepare":
        measure.prepare(evaluator, bank)
    else:
        assert stage in {"screen","full"}
        method, case = [(m,c) for c in sorted(evaluator.cases(bank),key=lambda x:x not in ("clean","cifar100n")) for m in METHODS][index]
        evaluator.fit(bank, method, case, stage)


if __name__ == "__main__":
    if sys.argv[1]=="order":
        acquire(sys.argv[2])
    else:
        evaluate(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
