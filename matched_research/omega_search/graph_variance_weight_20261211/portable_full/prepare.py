from pathlib import Path
import hashlib,json,pickle,sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
DATA=Path("/private/tmp/gv-full-simclr-20261211")
sys.path.insert(0,str(ROOT.parent/"local_simclr"))
import extract as ex
DRAW=2026121203
CASES=[("clean",0),*[("sym"+str(r),DRAW) for r in (20,30,40,50)],("cifar100n",0),*[("asym"+str(r),DRAW) for r in (20,30,40,50)]]
sha=ex.sha


@torch.inference_mode()
def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    pilot=json.loads((ROOT.parent/"local_simclr/manifest.json").read_text())
    for name in ("test","test_targets","train_targets"):
        source=ex.DATA/(name+".npy")
        assert sha(source)==pilot["files"][name]
        target=DATA/source.name
        if not target.exists():target.symlink_to(source)
    file=ex.DATA/"cifar-100-python/train"
    assert sha(file,"md5")=="16019d7e3df5f24257cddd939b257f8d"
    with file.open("rb") as f:source=pickle.load(f,encoding="bytes")
    clean=np.array(source[b"fine_labels"],np.int64)
    np.testing.assert_array_equal(clean,np.load(DATA/"train_targets.npy"))
    np.testing.assert_array_equal(clean,np.load(ex.DATA/"human/clean.npy"))
    h=ex.DATA/"human/human.npy";assert sha(h)==pilot["human"]["human_sha256"]
    raw=source[b"data"].reshape(50000,3,32,32)
    perm=np.random.RandomState(0).permutation(50000);eligible=np.sort(perm[:45000]);val=perm[45000:]
    np.save(DATA/"eligible_rows.npy",eligible);np.save(DATA/"validation_rows.npy",val)
    assert sha(DATA/"eligible_rows.npy")=="95fc64b216a9ab2c3794df0022ce7784ad1cf69022437b0a703b1aac72a7961c"
    assert not np.intersect1d(eligible,val).size
    fine_to_next=np.full(100,-1)
    coarse=np.array(source[b"coarse_labels"])
    for group in np.unique(coarse):
        members=np.unique(clean[group==coarse]);assert len(members)==5
        fine_to_next[members]=np.roll(members,-1)
    annotations={"clean_0":clean,"cifar100n_0":np.load(h)}
    for name in ("sym","asym"):
        rng=np.random.default_rng(np.random.SeedSequence([DRAW,int(name=="asym")]))
        ix=rng.permutation(len(clean))
        wrong=(clean+rng.integers(1,100,len(clean)))%100 if name=="sym" else fine_to_next[clean]
        for rate in (20,30,40,50):
            obs=clean.copy();take=ix[:len(ix)*rate//100];obs[take]=wrong[take]
            assert (obs!=clean).sum()==len(take)
            annotations[f"{name}{rate}_{DRAW}"]=obs
    for k,v in annotations.items():np.save(DATA/f"observed_{k}.npy",v)
    ck=Path("/tmp/cov-simclr-cifar100.pth.tar")
    assert sha(ck)==pilot["checkpoint_sha256"] and torch.backends.mps.is_available()
    if not (DATA/"train.npy").exists():
        torch.set_num_threads(2)
        model=ex.resnet18()["backbone"]
        state=torch.load(ck,map_location="cpu",weights_only=True)
        model.load_state_dict({k.removeprefix("backbone."):v for k,v in state.items() if k.startswith("backbone.")},strict=True)
        model.eval().to("mps")
        avg=torch.tensor([.5071,.4867,.4408],device="mps")[None,:,None,None]
        std=torch.tensor([.2675,.2565,.2761],device="mps")[None,:,None,None]
        target=DATA/"train.pending.npy";bank=np.lib.format.open_memmap(target,mode="w+",shape=(50000,512),dtype="float32")
        for i in range(0,len(raw),128):
            x=torch.from_numpy(raw[i:i+128]).to("mps").float()/255.
            bank[i:i+len(x)]=model((x-avg)/std).cpu().numpy()
            if i%8192==0:print("features",i,len(raw),flush=True)
        assert np.isfinite(bank).all() and np.linalg.norm(bank,axis=1).min()>0
        bank.flush();del bank;target.replace(DATA/"train.npy")
    rawbank=np.load(DATA/"train.npy",mmap_mode="r")
    for name,ids in (("eligible",eligible),("validation",val)):
        np.save(DATA/(name+".npy"),rawbank[ids])
    old=np.load(ex.DATA/"eligible_rows.npy");np.testing.assert_allclose(rawbank[old[:128]],np.load(ex.DATA/"eligible.npy")[:128],atol=4e-5,rtol=1e-4)
    (ROOT/"manifest.json").write_text(json.dumps(dict(checkpoint_sha256=sha(ck),device="mps",eligible=len(eligible),validation=len(val),test=10000,
      files={k:sha(DATA/(k+".npy")) for k in ("train","eligible","eligible_rows","validation_rows","test","test_targets","train_targets")},
      labels={k:sha(DATA/f"observed_{k}.npy") for k in annotations},eligible_flips={k:int(np.sum(v[eligible]!=clean[eligible])) for k,v in annotations.items()}),indent=2)+"\n")
    print("Verified feature bank",len(rawbank),flush=True)


if __name__=="__main__":prepare()
