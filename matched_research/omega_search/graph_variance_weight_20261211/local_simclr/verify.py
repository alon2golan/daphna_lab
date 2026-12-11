"""Independent native MaxHerding replay and direct radius graph validation."""
import ast
import hashlib
import heapq
import json
from pathlib import Path
import numpy as np
import torch
from nearest import ROOT,DATA,norm


def run():
    src=ROOT.parents[1]/"balanced_coverage_20261211/gaussian_order.py"
    text=src.read_text()
    n=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=="choose")
    ns=dict(np=np,heapq=heapq)
    exec(compile(ast.get_source_segment(text,n),str(src),"exec"),ns)
    a=np.load(DATA/"kernel.npy",mmap_mode="r")
    chosen=ns["choose"](a,1400)
    np.testing.assert_array_equal(chosen,np.load(DATA/"orders/maxherding.npy"))
    z=torch.from_numpy(norm(np.load(DATA/"eligible.npy")))
    changed=0
    for i in range(0,len(z),100):
        expected=(torch.cdist(z[i:i+100],z)<.65).numpy()
        changed+=int(np.count_nonzero(expected!=(a[i:i+100]>np.float32(np.exp(-.65**2)))))
    assert changed==0
    out=dict(replayed=1400,greedy_source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),radius_discrepancies=changed,
             eligible_pairs=len(a)**2,source_file="balanced_coverage_20261211/gaussian_order.py",kernel="unit feature RBF h=1",
             asymmetric_policy="next fine ID within the same verified CIFAR superclass")
    (ROOT/"replay.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":run()
