"""Check actual target weights on archived released-U histories, without further labels or fitting."""
import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from leverage_weights import leverage

ROOT=Path(__file__).resolve().parent
PROJECTS=ROOT.parent
PAPER=PROJECTS/"prototype_paper_controls_20261211/imagenet50"


def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest=json.loads((PROJECTS/"graph_variance_weight_20261211/imagenet50/evaluation_manifest.json").read_text())
    features=PROJECTS/"imagenet50_covsplit_20261208/npc_reference/inputs/train_features.npy"
    assert file_hash(features)==manifest["feature_sha256"]
    raw=np.load(features,mmap_mode="r")
    rows=[]
    for case in ("clean","sym50"):
        base=PROJECTS/"released_u_imagenet_20261211/rounds" if case=="clean" else PAPER/"rounds"/case
        with np.load(PAPER/"orders"/case/"released_uherding.npz") as f:
            order=f["local"]
        for b in (100,800):
            folder=base/f"{b+100:04d}"
            with np.load(folder/"history.npz") as f:
                selected=f["previous"]
                candidate=f["can"] if "can" in f else f["candidate"]
                temperature=float(f["temperature"])
            np.testing.assert_array_equal(selected,order[:b])
            positions=np.linspace(0,len(candidate)-1,1024,dtype=int)
            sample=candidate[positions]
            ids=np.r_[selected,sample]
            assert len(np.unique(ids))==len(ids) and temperature>0
            unit=np.asarray(raw[ids],np.float32)
            unit/=np.linalg.norm(unit,axis=1,keepdims=True)
            model=folder/"probe/best.pt"
            state=torch.load(model,map_location="cpu",weights_only=True)["state_dict"]
            z=torch.from_numpy(unit)
            hidden=torch.relu(torch.nn.functional.linear(z,state["network.0.weight"],state["network.0.bias"]))
            logits=torch.nn.functional.linear(hidden,state["network.2.weight"],state["network.2.bias"])
            top=torch.topk(torch.softmax(logits/temperature,dim=1),2,dim=1).values
            ambiguity=(1.-top[:,0]+top[:,1]).numpy()[b:]
            with (folder/"uncertainty.pkl").open("rb") as f:
                original=pickle.load(f)[-1]
            np.testing.assert_allclose(ambiguity,original[b+positions],atol=1e-5,rtol=2e-4)
            for geometry,vectors in (("hidden",hidden.numpy()),("raw",unit)):
                ell=leverage(vectors,b)[b:]
                vanilla=ambiguity/ambiguity.sum()
                changed=ambiguity*ell
                changed/=changed.sum()
                take=int(np.ceil(len(sample)/10))
                old_top=np.lexsort((sample,-vanilla))[:take]
                new_top=np.lexsort((sample,-changed))[:take]
                rows.append(dict(condition=case,input_labels=b,sample=len(sample),candidate_count=len(candidate),geometry=geometry,
                    annotation_sha256=manifest["annotations"][case][1],probe_sha256=file_hash(model),
                    median_ambiguity=float(np.median(ambiguity)),low_leverage=float(np.quantile(ell,.1)),
                    median_leverage=float(np.median(ell)),high_leverage=float(np.quantile(ell,.9)),
                    rank_correlation=float(spearmanr(vanilla,changed).statistic),
                    redistributed_mass=float(.5*np.abs(vanilla-changed).sum()),top_decile_overlap=len(np.intersect1d(old_top,new_top))/take))
    with (ROOT/"imagenet50/weight_geometry.csv").open("w") as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print("Verified original calibrated GPU margins on every sampled target; completed",len(rows),"geometry comparisons.")


if __name__=="__main__":main()
