"""Pinned SCAN backbone, official fine labels, then a deterministic eligible-only split."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[3]
DATA=Path("/tmp/gv-local-simclr-20261211")
sys.path[:0]=[str(REPO/"scan"),str(REPO/"matched_research/human_grid")]
from models.resnet_cifar import resnet18
from prepare_labels import prepare


def sha(p,alg="sha256"):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,alg).hexdigest()


@torch.inference_mode()
def run():
    ck=Path("/tmp/cov-simclr-cifar100.pth.tar")
    assert sha(ck)=="8bc7074fa2f224c0224db32eff379e4b27a1a716f324d3716beeeaa139ff7344"
    device="mps" if torch.backends.mps.is_available() else "cpu"
    state=torch.load(ck,map_location="cpu",weights_only=True)
    model=resnet18()["backbone"]
    model.load_state_dict({k.removeprefix("backbone."):v for k,v in state.items() if k.startswith("backbone.")},strict=True)
    model=model.eval().to(device)
    avg=torch.tensor([.5071,.4867,.4408],device=device)[None,:,None,None]
    std=torch.tensor([.2675,.2565,.2761],device=device)[None,:,None,None]
    splits={}
    for split,md5,n in [("train","16019d7e3df5f24257cddd939b257f8d",50000),("test","f0ef6b0ae62326f3e7ffdfab6717acfc",10000)]:
        path=DATA/"cifar-100-python"/split
        assert sha(path,"md5")==md5
        with path.open("rb") as f:raw=pickle.load(f,encoding="bytes")
        y=np.asarray(raw[b"fine_labels"],np.int64)
        assert len(y)==n
        np.save(DATA/(split+"_targets.npy"),y)
        if split=="train":
            prepare(DATA/"human.pt",DATA/"train_targets.npy",DATA/"human")
            perm=np.random.default_rng(731291).permutation(n)
            splits["eligible"]=np.sort(perm[:5000]);splits["validation"]=np.sort(perm[5000:10000])
            assert not np.intersect1d(*splits.values()).size
            for k,v in splits.items():np.save(DATA/(k+"_rows.npy"),v)
            full={("clean",0):y,("cifar100n",0):np.load(DATA/"human/human.npy")}
            coarse=np.asarray(raw[b"coarse_labels"])
            successor=np.full(100,-1)
            for coarse_id in np.unique(coarse):
                members=np.unique(y[coarse==coarse_id]); assert len(members)==5
                successor[members]=np.roll(members,-1)
            assert np.all(successor>=0)
            for draw in (931,932):
                for family in ("sym","asym"):
                    rng=np.random.default_rng(np.random.SeedSequence([draw,int(family=="asym")]))
                    order=rng.permutation(n)
                    wrong=(y+rng.integers(1,100,n))%100 if family=="sym" else successor[y]
                    for r in (20,30,40,50):
                        a=y.copy();idx=order[:n*r//100];a[idx]=wrong[idx];full[(family+str(r),draw)]=a
            labels={}
            for (c,s),a in full.items():
                fn=DATA/f"observed_{c}_{s}.npy";np.save(fn,a)
                labels[f"{c}_{s}"]=sha(fn)
        for name,ix in (splits.items() if split=="train" else [("test",np.arange(n))]):
            img=raw[b"data"].reshape(n,3,32,32)[ix]
            z=np.empty((len(ix),512),np.float32)
            for i in range(0,len(ix),128):
                ten=torch.from_numpy(img[i:i+128]).to(device).float()/255.
                z[i:i+128]=model((ten-avg)/std).cpu().numpy()
            assert np.isfinite(z).all() and (np.linalg.norm(z,axis=1)>0).all()
            np.save(DATA/(name+".npy"),z)
            print(name,z.shape,flush=True)
    out=dict(pool_seed=731291,device=device,checkpoint_sha256=sha(ck),human=json.loads((DATA/"human/manifest.json").read_text()),
             files={name:sha(DATA/(name+".npy")) for name in ("eligible","validation","test","eligible_rows","validation_rows","train_targets","test_targets")},
             labels=labels)
    (ROOT/"manifest.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":run()
