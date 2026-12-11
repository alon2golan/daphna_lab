"""Held-out-free margin acquisition: fit only on this trajectory's known noisy labels."""
from pathlib import Path
import inspect,os
from tempfile import TemporaryDirectory
import numpy as np
from scipy import sparse
import torch
from prepare import CASES,DATA,ROOT
from evaluate_full import native,nearest,config
import selector


def run():
    # Score all five geometry policies before label-dependent U-Herding consumes this CPU slot.
    # Stage privately so the continuously running native scorer has a separate temporary CSV.
    native_nn=DATA/"geometry_nn";native_nn.mkdir(exist_ok=True)
    manifest=native_nn/"manifest.json"
    if not manifest.exists():manifest.symlink_to(ROOT/"manifest.json")
    nearest.ROOT=native_nn;nearest.DATA=DATA;nearest.CASES=CASES;nearest.run()
    if len(list((DATA/"orders").glob("uherding_*.npy")))==0:
        import shutil
        tmp=ROOT/"nearest.verified.pending"
        shutil.copyfile(native_nn/"nearest.csv",tmp);tmp.replace(ROOT/"nearest.csv")
    cfg=config();x=np.load(DATA/"eligible.npy");z=native.norm(x)
    ids=np.load(DATA/"eligible_rows.npy");kernel=np.load(DATA/"kernel.npy",mmap_mode="r")
    common=np.load(DATA/"orders/maxherding.npy")[:100];graph=sparse.load_npz(DATA/"unit_positive_edges.npz")
    ev=native.evaluate
    original=inspect.getsource(ev.calibrated_margin)
    ctx=dict(ev.__dict__);ctx["logits"]=lambda model,features:ev.logits(model,features,device="cpu")
    exec(compile(original.replace('"cuda"','"cpu"'),str(inspect.getfile(ev.calibrated_margin)),"exec"),ctx)
    for c,d in CASES:
        name=f"uherding_{c}_{d}";target=DATA/"orders"/(name+".npy")
        if target.exists():continue
        state=DATA/(name+".state.npy")
        picked=np.load(state) if state.exists() else common.copy()
        np.testing.assert_array_equal(picked[:100],common)
        obs=np.load(DATA/f"observed_{c}_{d}.npy")[ids]
        covered=np.zeros(len(ids))
        for i in range(0,len(picked),16):np.maximum(covered,kernel[picked[i:i+16]].max(axis=0),out=covered)
        while len(picked)<1400:
            with TemporaryDirectory(dir=DATA) as temp:
                w,_=ctx["calibrated_margin"](x,z,picked,obs[picked],cfg,Path(temp)/"fit")
            additions=selector.gaussian_batch(graph,covered,picked,w,100)
            picked=np.r_[picked,additions];assert len(picked)==len(np.unique(picked))
            tmp=state.with_suffix(".pending.npy");np.save(tmp,picked);tmp.replace(state)
        with target.with_suffix(".pending").open("wb") as f:np.save(f,picked)
        target.with_suffix(".pending").replace(target)
        print(name,len(picked),flush=True)


if __name__=="__main__":run()
