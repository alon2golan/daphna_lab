"""Residual-metric Gaussian acquisitions, unchanged all-labeled raw-feature evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
P = Path("/cs/labs/daphna/tomn/projects")
ARMS = ("residual_metric", "global_metric")


def select(bank):
    import torch
    from gaussian_order import choose
    from geometry import sha
    from select_targets import nearest_other, unit
    from metric_local import transform
    from pilot_common import module_at, BAL
    src = P/"imagenet50_covsplit_20261208" if bank=="imagenet50" else P/"cifar100_covsplit_20261208"/bank
    geo = Path(json.loads((src/"plan.json").read_text())["geometry"]) if bank=="byol" else src/"geometry"
    meta = json.loads((BAL/bank/"geometry.json").read_text())
    original = (P/"cifar100_broadcast_margin_20261129/sparse/cache/first.npy" if bank=="byol" else geo/"cache/first.npy")
    raw_path = geo/"rbf.npy"
    ids_path = src/"inputs/eligible.npy"
    common = module_at("two_representative", P/"covherding_two_representative_20261211/study.py")
    assert sha(raw_path)==common.KERNEL_SHA[bank]
    assert sha(Path(meta["features_path"]))==meta["feature_sha256"] and sha(ids_path)==meta["eligible_sha256"]
    ids = np.load(ids_path)
    z = unit(np.ascontiguousarray(np.load(meta["features_path"],mmap_mode="r")[ids]))
    raw = np.load(raw_path,mmap_mode="r")
    np.testing.assert_array_equal(choose(raw,100),np.load(original)[:100])
    near = nearest_other(raw)
    del raw
    audit = dict(bank=bank,k=13,feature_sha256=meta["feature_sha256"],eligible_sha256=meta["eligible_sha256"],
                 raw_kernel_sha256=common.KERNEL_SHA[bank],raw_first100_exact=True,metric_source_sha256=sha(ROOT/"metric_local.py"))
    kernel=np.empty((len(z),len(z)),dtype=np.float32)
    for arm in ARMS:
        v,_=transform(z,np.empty_like(z[:0]),near if arm=="residual_metric" else None)
        v=unit(v-z.mean(axis=0,dtype=np.float64)).astype(np.float32)
        x=torch.from_numpy(v)
        for lo in range(0,len(z),128):
            kernel[lo:lo+128]=torch.cdist(x[lo:lo+128],x).square_().neg_().exp_().numpy()
        np.testing.assert_allclose(kernel[0,:100],np.exp(-((v[0]-v[:100])**2).sum(axis=1)),atol=2e-6)
        picks=choose(kernel,1400)
        assert len(np.unique(picks))==1400
        out=ROOT/bank/"orders"
        out.mkdir(exist_ok=True)
        path=out/(arm+".npz")
        np.savez(path,local=picks,rows=ids[picks])
        audit[arm+"_sha256"]=sha(path)
        print(arm,audit[arm+"_sha256"],flush=True)
    (ROOT/bank/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")


def nearest(bank):
    import pilot_common as pc
    for arm in ARMS:
        pc.ROOT,pc.METHOD=ROOT,arm
        pc.nearest(bank)
        (ROOT/bank/"nearest.csv").replace(ROOT/bank/(arm+".csv"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("bank",choices=["byol","simclr","imagenet50"])
    p.add_argument("stage",choices=["select","nearest","prepare","fit","export"])
    p.add_argument("index",type=int,nargs="?")
    a=p.parse_args()
    if a.stage=="select":
        select(a.bank)
    elif a.stage=="nearest":
        nearest(a.bank)
    else:
        import csv
        from pilot_common import module_at
        with (ROOT/a.bank/"summary.csv").open() as f:
            summary=list(csv.DictReader(f))
        assert len(summary)==(5 if a.bank=="imagenet50" else 6)
        assert all(r["advance_native"]=="True" for r in summary)
        driver=module_at("native_metric_driver",P/"covherding_two_representative_20261211/study.py")
        driver.METHOD,driver.ROOT=ARMS[0],ROOT
        driver.evaluate(a.bank,a.stage,a.index)
