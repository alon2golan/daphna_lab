"""Recheck the old BYOL warm-start predictions; resample test images jointly across all fitted models."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

P = Path("/cs/labs/daphna/tomn/projects")
HERE = Path(__file__).resolve().parent
CANDIDATE = "backup_coverage"
REFS = ("maxherding","uherding","js","observed_10","soft_10")
CASES = ("clean","sym30","sym50","asym30","asym50")
BUDGETS = (800,1200,2000)


def read(path):
    return json.loads(path.read_text())


def pack(path):
    candidate = P / "cifar_backup_mlp_transfer_20261127"
    archive = P / "cifar100_herding_20261119/study"
    followup = P / "cifar100_js_followup_20261120/study"
    manifest = read(archive / "inputs/provenance.json")
    bank = {}
    for k in ("test.labels","test.sample_ids"):
        f=Path(manifest["files"][k])
        if hashlib.sha256(f.read_bytes()).hexdigest()!=manifest["sha256"][k]:
            raise ValueError("Changed test bank")
        bank[k]=np.load(f)
    truth=bank["test.labels"]
    ids=bank["test.sample_ids"]
    np.testing.assert_array_equal(np.unique(truth,return_counts=True)[1], np.full(100,100))
    bits=[]
    for c in CASES:
        recorded=read(candidate/f"{c}.json")
        if (recorded["condition"],recorded["seed"],recorded["epochs"],recorded["test_count"])!=(c,0,300,10000):
            raise ValueError("Changed old follow-up")
        for b,cell in zip(BUDGETS,recorded["cases"],strict=True):
            if cell["budget"]!=b:
                raise ValueError("Changed old budget")
            for m in (*REFS,CANDIDATE):
                root=candidate if m==CANDIDATE else followup if m in REFS[3:] else archive
                meta=read(root/"trajectories"/f"{c}_{m}"/f"budget_{b:04d}/metrics.json")
                if meta["membership_key"]!=cell["scores"][m]["membership_key"]:
                    raise ValueError("Wrong old classifier")
                folder=Path(meta["classifier_checkpoint"]).parent
                np.testing.assert_array_equal(np.load(folder/"test_sample_ids.npy"),ids)
                hit=np.load(folder/"test_predictions.npy")==truth
                np.testing.assert_allclose(100*hit.mean(),cell["scores"][m]["mlp"],rtol=0,atol=1e-6)
                bits.append(np.packbits(hit))
    np.savez_compressed(path, truth=truth, hits=np.stack(bits))


def intervals(path):
    with np.load(path) as bundle:
        truth=bundle["truth"]
        hits=np.unpackbits(bundle["hits"],axis=1)[:,np.argsort(truth,kind="stable")].reshape(5,3,6,10000)
    original=100*hits.mean(axis=3)
    flat=np.ascontiguousarray(hits.reshape(-1,len(truth)).T,dtype=np.float32)
    rng=np.random.default_rng(20261211)
    n=2048
    trials=[]
    for _ in range(n//64):
        count=rng.multinomial(100,np.full(100,.01),size=(64,100)).reshape(64,-1).astype(np.float32)
        trials.append((count@flat).reshape(64,5,3,6)*.01)
    sample=np.concatenate(trials)
    out=[]
    for name,indices in [(c,[i]) for i,c in enumerate(CASES)]+[("all_five",list(range(5)))]:
        for ref in ("maxherding","best_old"):
            expected=original[indices,:,:]
            comp=expected[:,:,:-1].max(axis=2) if ref=="best_old" else expected[:,:,0]
            delta=(expected[:,:,-1]-comp).round(6)
            block=sample[:,indices,:,:]
            bsref=block[:,:,:,:-1].max(axis=3) if ref=="best_old" else block[:,:,:,0]
            lo,hi=np.quantile((block[:,:,:,-1]-bsref).mean(axis=(1,2)),[.025,.975])
            out.append(dict(condition=name,reference=ref,budgets=len(delta.ravel()),wins=int((delta>0).sum()),
                            mean_pp=delta.mean(),lower_pp=float(lo),upper_pp=float(hi),bootstrap_replicates=n))
    with (HERE/"prior_warm_intervals.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        w.writeheader();w.writerows(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pack","intervals"))
    parser.add_argument("file",type=Path)
    args=parser.parse_args()
    (pack if args.action=="pack" else intervals)(args.file)
