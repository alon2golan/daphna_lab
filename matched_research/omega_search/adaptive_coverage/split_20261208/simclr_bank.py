"""Extract image features, fine labels and image IDs in a single canonical CIFAR-100 pass."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

PROJECT = Path("/cs/labs/daphna/tomn/projects")
BASE = PROJECT / "cifar100_covsplit_20261208"
BANK = BASE / "simclr_bank"
SOURCE = PROJECT / "cifar100_herding_20261119/source/scan"
sys.path.insert(0, str(SOURCE))
from models.resnet_cifar import resnet18

RELEASE = "https://drive.google.com/file/d/1huW-ChBVvKcx7t8HyDaWTQB5Li1Fht9x/view"
CHECKPOINT = BASE / "simclr-cifar100.pth.tar"
CHECKPOINT_SHA = "8bc7074fa2f224c0224db32eff379e4b27a1a716f324d3716beeeaa139ff7344"


def digest(path, name="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, name).hexdigest()


@torch.inference_mode()
def main():
    assert digest(CHECKPOINT) == CHECKPOINT_SHA
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    network = resnet18()["backbone"]
    network.load_state_dict({k.removeprefix("backbone."): v for k, v in weights.items() if k.startswith("backbone.")}, strict=True)
    network = network.eval().cuda()
    mean = torch.tensor([.5071, .4867, .4408], device="cuda")[None,:,None,None]
    std = torch.tensor([.2675, .2565, .2761], device="cuda")[None,:,None,None]
    BANK.mkdir(exist_ok=True)
    meta = dict(release=RELEASE, checkpoint_sha256=CHECKPOINT_SHA, backbone="ResNet18, 512-d before projection")
    for split, md5, count in [("train","16019d7e3df5f24257cddd939b257f8d",50000),
                              ("test","f0ef6b0ae62326f3e7ffdfab6717acfc",10000)]:
        path = Path("/cs/dataset/CIFAR/cifar-100-python") / split
        assert digest(path, "md5") == md5
        with path.open("rb") as f:
            raw = pickle.load(f, encoding="bytes")
        image_rows = raw[b"data"].reshape(count,3,32,32)
        labels = np.asarray(raw[b"fine_labels"], dtype=np.int64)
        names = raw[b"filenames"]
        assert len(names) == len(labels) == count
        # Official CIFAR archives repeat a filename in each split. The row of the
        # pinned raw split is the image ID, including for those duplicate names.
        ids = np.arange(count, dtype=np.int64)
        # Every output row retains the same raw image index used to read its label.
        feats = np.empty((count,512), np.float32)
        for start in range(0, count, 256):
            stop = min(start+256,count)
            x = torch.from_numpy(image_rows[start:stop]).cuda().float().div_(255)
            feats[start:stop] = network((x-mean)/std).cpu().numpy()
        assert np.isfinite(feats).all()
        np.save(BANK / (split+".npy"), feats)
        np.save(BANK / (split+"_targets.npy"), labels)
        np.save(BANK / (split+"_filenames.npy"), np.asarray(names))
        np.save(BANK / (split+"_ids.npy"), ids)
        meta[split] = dict(raw_md5=md5, count=count, features=digest(BANK/(split+".npy")),
                           targets=digest(BANK/(split+"_targets.npy")), filenames=digest(BANK/(split+"_filenames.npy")),
                           ids=digest(BANK/(split+"_ids.npy")))
    temp = BANK / "alignment.tmp"
    temp.write_text(json.dumps(meta, indent=2))
    os.replace(temp, BANK/"alignment.json")
    print(meta, flush=True)


if __name__ == "__main__":
    main()
