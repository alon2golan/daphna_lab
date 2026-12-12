"""One representation-deficit vote in either original full-pool selector."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from deficit import moments, vote, update, check


HERE = Path(__file__).resolve().parent
LIB = HERE.parent
BASE = LIB / "graph_variance_weight_20261211"
METHODS = ("deficit_max", "opposite_max", "deficit_pc", "opposite_pc")


def verify(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def acquire(bank):
    check()
    verify(BASE/"order.py", "752b974843b4e208c06fd8486d7a0e489b62f3766a3f4418e53ab2d32917961c")
    verify(BASE/"selector.py", "21a1dfb0995d51b1ef964982d98e0d4d760fa99c6c334218f4320d7d7d367d32")
    sys.path.insert(0,str(BASE))
    from order import raw_inputs, load_source
    from selector import gaussian_batch, positive_edges

    kernel, balls, eligible, max_ref, pc_ref, audit = raw_inputs(bank)
    pc = load_source("cifar100_probcover_all_20261202/run.py", "checked_ball",
                     "1752cae4a82b87f5d9c80c61f6e059a5bc2f021e9f0ffc88eb57ccbb33e02b17")
    original, weighted = pc.selectors()
    graph = np.stack(balls.nonzero())
    out = HERE / bank / "orders"
    out.mkdir(parents=True, exist_ok=True)
    state = moments(kernel)
    n = len(kernel)
    ones = np.ones(n)
    audit.update(arms={}, moment_hash=hashlib.sha256(np.stack(state).astype("<f8").tobytes()).hexdigest())
    for parent, ref in (("pc",pc_ref),("max",max_ref)):
        for mode in ("unit","deficit","opposite"):
            method = f"{mode}_{parent}"
            seen = np.zeros(n)
            hist = []
            covered = np.zeros(n)
            trace = []
            for b in range(0,1400,100):
                w = ones if mode=="unit" else vote(state, seen, b, mode=="opposite")
                if parent=="pc":
                    ids = np.asarray(hist,dtype=np.int64)
                    picked = np.array(pc.query(original, weighted, graph, ids, w),dtype=int)
                    if mode == "unit":
                        np.testing.assert_array_equal(picked, pc.query(original,None,graph,ids,ones))
                else:
                    if b==0 and mode!="unit":
                        picked = np.asarray(ref[:100])
                        covered = start.copy()
                    else:
                        picked = np.asarray(gaussian_batch(kernel if b==0 else edges, covered, hist, w, 100))
                    if b==0 and mode=="unit":
                        start = covered.copy()
                        edges = positive_edges(kernel, start)
                if mode=="unit" or b==0:
                    np.testing.assert_array_equal(picked, ref[b:b+100])
                update(kernel, state, seen, picked)
                hist.extend(picked)
                assert len(set(hist)) == len(hist) == b+100
                trace.append(dict(budget=b+100, different=len(set(hist)-set(ref[:b+100])),
                                  weights=np.quantile(w,[.05,.50,.95]).tolist()))
            rows = eligible[hist]
            np.savez_compressed(out/(method+".npz"),local=hist,rows=rows)
            audit["arms"][method] = dict(trace=trace, unit_replay=1400,
                order_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest())
            (out.parent/"order_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
            print(bank, method, trace[-1], flush=True)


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
        method, case = [(m,c) for c in evaluator.cases(bank) for m in METHODS][index]
        evaluator.fit(bank, method, case, stage)


if __name__ == "__main__":
    if sys.argv[1]=="order":
        acquire(sys.argv[2])
    else:
        evaluate(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
