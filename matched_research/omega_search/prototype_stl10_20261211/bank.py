"""Extract only labeled splits from the authors' frozen SimCLR model and Stanford images."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import numpy as np
import torch
from resnet_stl import resnet18

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"inputs"
FILES={"train_X.bin":"918c2871b30a85fa023e0c44e0bee87f","train_y.bin":"5a34089d4802c674881badbb80307741",
       "test_X.bin":"7f263ba9f9e0b06b93213547f721ac82","test_y.bin":"36f9794fa4beb8a2c72628de14fa638e"}
URL="https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"
CHECKPOINT="https://drive.usercontent.google.com/download?id=1261NDFfXuKR2Dh4RWHYYhcicdcPag9NZ&export=download&confirm=t"


def sha(p,alg="sha256"):
    with p.open("rb") as f:return hashlib.file_digest(f,alg).hexdigest()


def run():
    DATA.mkdir(exist_ok=True)
    if not all((DATA/n).is_file() and sha(DATA/n,"md5")==h for n,h in FILES.items()):
        proc=subprocess.Popen(["curl","-fLsS",URL],stdout=subprocess.PIPE)
        remaining=set(FILES)
        try:
            with tarfile.open(fileobj=proc.stdout,mode="r|gz") as archive:
                for member in archive:
                    n=Path(member.name).name
                    if n in remaining:
                        with (DATA/n).open("wb") as f:shutil.copyfileobj(archive.extractfile(member),f)
                        assert sha(DATA/n,"md5")==FILES[n]
                        remaining.remove(n)
                        if not remaining:break
        finally:
            proc.stdout.close();proc.terminate();proc.wait()
        assert not remaining
    path=DATA/"pretext.pth.tar"
    if not path.exists():
        subprocess.run(["curl","-fLsS",CHECKPOINT,"-o",str(path)],check=True)
    state=torch.load(path,map_location="cpu",weights_only=True)
    state=state.get("model",state)
    net=resnet18()["backbone"]
    sd={k.removeprefix("backbone."):v for k,v in state.items() if k.startswith("backbone.")}
    net.load_state_dict(sd,strict=True);net.eval()
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    keys={}
    for split,count in (("train",5000),("test",8000)):
        y=np.fromfile(DATA/(split+"_y.bin"),dtype="uint8").astype(np.int64)-1
        np.testing.assert_array_equal(np.bincount(y),np.full(10,count//10))
        raw=np.memmap(DATA/(split+"_X.bin"),dtype="uint8",mode="r",shape=(count,3,96,96))
        z=np.empty((count,512),np.float32)
        with torch.inference_mode():
            for i in range(0,count,64):
                images=torch.from_numpy(raw[i:i+64].transpose(0,1,3,2).copy()).float()/255
                z[i:i+64]=net((images-mean)/std).numpy()
        assert np.isfinite(z).all() and (np.linalg.norm(z,axis=1)>0).all()
        for name,arr in ((split+"_features",z),(split+"_targets",y)):
            target=DATA/(name+".npy");np.save(target,arr);keys[name]=sha(target)
    y=np.load(DATA/"train_targets.npy")
    for draw in (21,22):
        rng=np.random.default_rng(draw); order=rng.permutation(len(y));replacement=(y+rng.integers(1,10,len(y)))%10
        for rate in (20,30,40,50):
            src=y.copy();ix=order[:len(y)*rate//100];src[ix]=replacement[ix]
            assert np.count_nonzero(src!=y)==len(ix)
            name=f"sym{rate}_draw{draw}";target=DATA/(name+".npy");np.save(target,src);keys[name]=sha(target)
    (DATA/"manifest.json").write_text(json.dumps(dict(official_dataset_url=URL,released_checkpoint_url=CHECKPOINT,
        checkpoint_sha256=sha(path),input_md5=FILES,backbone_sha256=sha(ROOT/"resnet_stl.py"),files=keys),indent=2)+"\n")


if __name__=="__main__":run()
