"""Rebuild released solo-learn CIFAR-100 representations on canonical image rows."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from torchvision.models import resnet18


ROOT=Path(__file__).resolve().parent
DATA=Path("/private/tmp/local-bank-recovery-20261212")
BASE=Path("/private/tmp/gv-full-simclr-20261211")
RAW=Path("/private/tmp/gv-local-simclr-20261211/cifar-100-python")
HUMAN=Path("/private/tmp/gv-local-simclr-20261211/human")
ORIGINAL={
    "byol": ("4e91020dcd15d77dcbe35ad32e63020bd156ad610808866ae49eb696d2035476","d7ba6cfb072039698da1b4e67fe97636ab0d4e6b6158bd9d66b42959bab18e36"),
    "barlow": ("dbd9248206dc68127ec7eb0665fc6d1c4c7e7d5fd09f93d98be62154465f3846","49652980b0960d5da52ff107dd58607c8735caa89c86831c12e14c23c6e7b621"),
}
PIN={
    "byol": ("c284d133f4e2f1f78a13bf8a20b20d2d580ade3605a7a96b101a2dafd7c19313","7d71f4711a8e93f48387d633e48be7b4aa28e6b1fd7ccec545227c139c37fc22","byol"),
    "barlow": ("e9ce1b0aab0c1aa1cde546ab44d5cec2d36a3e7ca98fee86433a353526316e19","1db989cb13b5d623ba3d052013ccd961da1a9a369d85feb40e1125b4a2dbfb4a","barlow_twins"),
}
RAW_MD5={"train":"16019d7e3df5f24257cddd939b257f8d","test":"f0ef6b0ae62326f3e7ffdfab6717acfc"}
HUMAN_SHA="fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"


def digest(path, algorithm="sha256"):
    with path.open("rb") as file:
        return hashlib.file_digest(file,algorithm).hexdigest()


def link(path, dest):
    if dest.exists():
        assert digest(path)==digest(dest)
    else:
        dest.symlink_to(path)


def files():
    bank={}
    for split,n in (("train",50000),("test",10000)):
        path=RAW/split
        assert digest(path,"md5")==RAW_MD5[split]
        with path.open("rb") as stream:
            raw=pickle.load(stream,encoding="bytes")
        labels=np.asarray(raw[b"fine_labels"],dtype=np.int64)
        assert len(labels)==len(raw[b"filenames"])==len(raw[b"data"])==n
        np.testing.assert_array_equal(labels,np.load(BASE/(split+"_targets.npy")))
        if split=="train":
            np.testing.assert_array_equal(labels,np.load(HUMAN/"clean.npy"))
            assert digest(HUMAN/"human.npy")==HUMAN_SHA
            np.testing.assert_array_equal(np.load(HUMAN/"human.npy"),np.load(BASE/"observed_cifar100n_0.npy"))
        bank[split]=(raw[b"data"].reshape(-1,3,32,32),labels,raw[b"filenames"])
    return bank


def model(name):
    checkpoint,params=(DATA/f"{name}-{s}.download" for s in (1,2))
    sha,configsha,method=PIN[name]
    assert digest(checkpoint)==sha and digest(params)==configsha
    cfg=json.loads(params.read_text())
    assert cfg["dataset"]=="cifar100" and cfg["method"]==method
    assert cfg.get("encoder",cfg.get("backbone"))=="resnet18"
    loaded=torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert loaded["epoch"]==1000 and loaded["global_step"]==195000
    state=loaded["state_dict"]
    net=resnet18(weights=None,zero_init_residual=cfg["zero_init_residual"])
    net.fc=torch.nn.Identity()
    net.conv1=torch.nn.Conv2d(3,64,kernel_size=3,stride=1,padding=2,bias=False)
    net.maxpool=torch.nn.Identity()
    net.load_state_dict({k.removeprefix("backbone."):v for k,v in state.items() if k.startswith("backbone.")},strict=True)
    head=torch.nn.Linear(512,100)
    head.load_state_dict({k.removeprefix("classifier."):v for k,v in state.items() if k.startswith("classifier.")},strict=True)
    return net.eval(),head.eval()


@torch.inference_mode()
def extract(name,device):
    raw=files()
    certified=json.loads((ROOT.parent/"graph_variance_weight_20261211/portable_full/manifest.json").read_text())
    folder=DATA/name;folder.mkdir(parents=True,exist_ok=True)
    for item in ("train_targets","test_targets","eligible_rows","validation_rows"):
        path=BASE/(item+".npy")
        assert digest(path)==certified["files"][item]
        link(path,folder/path.name)
    eligible=np.load(folder/"eligible_rows.npy")
    val=np.load(folder/"validation_rows.npy")
    assert len(np.unique(np.r_[eligible,val]))==50000
    for label,key in certified["labels"].items():
        path=BASE/f"observed_{label}.npy"
        assert digest(path)==key and len(np.load(path,mmap_mode="r"))==50000
        link(path,folder/path.name)
    cpu,head=model(name)
    net,_=model(name)
    net.to(device)
    mu=torch.tensor((.4914,.4822,.4465),dtype=torch.float32).view(1,3,1,1)
    sd=torch.tensor((.247,.243,.261),dtype=torch.float32).view(1,3,1,1)
    def normalized(a):
        return (torch.from_numpy(a).float().div(255)-mu)/sd
    progress={}
    for split,(images,labels,names) in raw.items():
        target=folder/(split+".npy")
        pending=target.with_suffix(".pending.npy")
        mapped=np.lib.format.open_memmap(pending,mode="w+",shape=(len(labels),512),dtype=np.float32)
        for lo in range(0,len(images),256):
            xx=normalized(images[lo:lo+256])
            mapped[lo:lo+len(xx)]=net(xx.to(device)).cpu().numpy()
            if lo==0:
                expected=cpu(xx[:24]).numpy()
                np.testing.assert_allclose(mapped[:24],expected,atol=2e-5,rtol=2e-4)
            if lo%8192==0:print(name,split,lo,flush=True)
        mapped.flush()
        assert np.isfinite(mapped).all() and np.min(np.linalg.norm(mapped,axis=1))>0
        hits=0
        for lo in range(0,len(labels),512):
            xx=torch.from_numpy(mapped[lo:lo+512])
            hits+=int(np.sum(head(xx).argmax(1).numpy()==labels[lo:lo+512]))
        del mapped
        pending.replace(target)
        part=0 if split=="train" else 1
        progress[split]=dict(rows=len(labels),shape=[len(labels),512],sha256=digest(target),archive_sha256=ORIGINAL[name][part],
            imported_probe_accuracy=100*hits/len(labels),row_filenames_sha256=hashlib.sha256(b"\n".join(names)).hexdigest())
        progress[split]["exact_archived_bytes"]=progress[split]["sha256"]==ORIGINAL[name][part]
    train=np.load(folder/"train.npy",mmap_mode="r")
    for split,idx in (("eligible",eligible),("validation",val)):
        path=folder/(split+".npy")
        np.save(path,train[idx])
        np.testing.assert_array_equal(np.load(path,mmap_mode="r"),train[idx])
        progress[split]=dict(rows=len(idx),sha256=digest(path))
    manifest=dict(bank="CIFAR-100 solo-learn "+name,device=device,pytorch=torch.__version__,encoder="published online ResNet-18 before projector",
        checkpoint_sha256=PIN[name][0],args_sha256=PIN[name][1],global_step=195000,epoch=1000,train_split_md5=RAW_MD5,
        splits=progress,eligible_rows_sha256=digest(folder/"eligible_rows.npy"),validation_rows_sha256=digest(folder/"validation_rows.npy"),
        full_train_fine_sha256=digest(folder/"train_targets.npy"),full_test_fine_sha256=digest(folder/"test_targets.npy"),
        annotations=certified["labels"],source_revision="b69b4bd27472593919956d9ac58902a301537a4d",folder=str(folder))
    for dest in (folder/"manifest.json",ROOT/(name+"_manifest.json")):
        tmp=dest.with_suffix(".pending");tmp.write_text(json.dumps(manifest,indent=2)+"\n");tmp.replace(dest)
    print("Certified",name,json.dumps(progress),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("methods",nargs="+",choices=tuple(PIN));p.add_argument("--device",choices=["mps","cpu"],default="mps");args=p.parse_args()
    torch.set_num_threads(2)
    if args.device=="mps":assert torch.backends.mps.is_available()
    for method in args.methods:extract(method,args.device)
