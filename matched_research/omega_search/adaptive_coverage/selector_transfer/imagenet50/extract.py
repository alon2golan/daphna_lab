"""Extract BYOL for the SCAN ImageNet50 synsets, validating val labels against ILSVRC."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path("/cs/labs/daphna/tomn/projects/imagenet50_covsplit_20261208")
DATA = Path("/cs/dataset/ILSVRC2012")
DEVKIT = DATA / "ILSVRC2012_devkit_t12/data"
CHECKPOINT = Path("/cs/labs/daphna/itai.david/py_repos/imagenet_byol_resnet50/pretrain_res50x1.pth.tar")
BANK = ROOT / "inputs/bank"


def manifest(split):
    wnids = sorted(line.split()[0] for line in (ROOT / "imagenet_50.txt").read_text().splitlines() if line.strip())
    assert len(set(wnids)) == len(wnids) == 50
    meta = loadmat(DEVKIT / "meta.mat", squeeze_me=True, struct_as_record=False)["synsets"]
    official = {int(s.ILSVRC2012_ID): str(s.WNID) for s in meta if int(s.num_children) == 0}
    assert len(official) == 1000 and set(wnids) <= set(official.values())
    val_labels = np.loadtxt(DEVKIT / "ILSVRC2012_validation_ground_truth.txt", dtype=int)
    paths, labels = [], []
    for label, wnid in enumerate(wnids):
        rows = sorted((DATA / "dist" / ("val" if split == "test" else "train") / wnid).glob("*.JPEG"))
        if split == "test":
            assert len(rows) == 50
            assert all(official[val_labels[int(p.stem.split("_")[-1])-1]] == wnid for p in rows)
        else:
            assert 400 <= len(rows) <= 1400 and all(p.name.startswith(wnid + "_") for p in rows)
        paths.extend(rows)
        labels.extend([label] * len(rows))
    return wnids, paths, np.asarray(labels, dtype=np.int64)


def run(split, check_only):
    wnids, paths, labels = manifest(split)
    print(split, len(paths), len(wnids), flush=True)
    if check_only:
        return
    import sys
    sys.path.insert(0, "/cs/labs/daphna/tomn/projects/vast_expanded_20261019/runtime_deps")
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models
    from torchvision import transforms

    process = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                  transforms.ToTensor(), transforms.Normalize(
                                      [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    class Rows(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as img:
                return process(img.convert("RGB")), i

    model = models.resnet50(weights=None)
    model.fc = torch.nn.Identity()
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = saved.get("state_dict", saved)
    # Require exact feature weights; only the unused final classifier may be dropped.
    state = {k:v for k,v in state.items() if not k.startswith("fc.")}
    model.load_state_dict(state, strict=True)
    model.eval().cuda()
    BANK.mkdir(exist_ok=True, parents=True)
    tmp = BANK / f"{split}_features.pending.npy"
    features = np.lib.format.open_memmap(tmp, mode="w+", shape=(len(paths), 2048), dtype=np.float32)
    with torch.inference_mode():
        for images, indices in DataLoader(Rows(), batch_size=128, num_workers=6, shuffle=False):
            data = model(images.cuda()).cpu().numpy()
            assert np.isfinite(data).all() and (np.linalg.norm(data, axis=1) > 0).all()
            features[indices.numpy()] = data
    features.flush()
    del features
    np.save(BANK / f"{split}_targets.npy", labels)
    (BANK / f"{split}_files.txt").write_text("".join(f"{x.parent.name}/{x.name}\n" for x in paths))
    (BANK / f"{split}_manifest.json").write_text(json.dumps(dict(classes=wnids, split=split,
         rows=len(labels), checkpoint=str(CHECKPOINT), checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
         eval_labels="ILSVRC2012 validation official ground truth", columns=2048), indent=2))
    os.replace(tmp, BANK / f"{split}_features.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train","test"])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    run(args.split, args.check_only)
