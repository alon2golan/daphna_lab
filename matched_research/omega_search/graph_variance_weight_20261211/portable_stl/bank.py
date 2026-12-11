"""Recreate a public training/test feature bank; check every raw file before use."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parents[1] / "prototype_stl10_20261211"
BACKBONE = ROOT.parents[3] / "scan/models/resnet_stl.py"
CACHE = Path(os.environ.get("GRAPH_WEIGHT_STL_CACHE", "/private/tmp/graph-weight-stl10"))
DATA = CACHE / "inputs"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prepare():
    expected = json.loads((ORIGINAL / "manifest.json").read_text())
    assert digest(BACKBONE) == expected["backbone_sha256"]
    DATA.mkdir(parents=True, exist_ok=True)
    pretext = DATA / "pretext.pth.tar"
    if not pretext.exists():
        tmp = pretext.with_suffix(".part")
        subprocess.run(["curl","-fLsS","--retry","2",expected["released_checkpoint_url"],"-o",str(tmp)],check=True)
        if digest(tmp) != expected["checkpoint_sha256"]:
            raise ValueError("The published STL-10 checkpoint did not match the reference hash")
        tmp.replace(pretext)
    assert digest(pretext) == expected["checkpoint_sha256"]
    sys.path.insert(0, str(BACKBONE.parent))
    spec = importlib.util.spec_from_file_location("original_stl10_inputs", ORIGINAL / "bank.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.torch.set_num_threads(2)
    original.torch.set_num_interop_threads(1)
    original.DATA = DATA
    original.ROOT = CACHE
    source_link = CACHE / "resnet_stl.py"
    if not source_link.exists():
        source_link.symlink_to(BACKBONE)
    if not (DATA / "manifest.json").exists():
        original.run()
    new = json.loads((DATA/"manifest.json").read_text())
    for name, checksum in expected["files"].items():
        if not name.endswith("_features"):
            assert new["files"][name] == checksum, name
        assert digest(DATA / (name+".npy")) == new["files"][name]
    for name, h in expected["input_md5"].items():
        with (DATA/name).open("rb") as src:
            assert hashlib.file_digest(src,"md5").hexdigest()==h
    summary = dict(checkpoint_sha256=digest(pretext), raw_hashes=expected["input_md5"], backbone_sha256=digest(BACKBONE),
                   feature_hashes={k:new["files"][k] for k in ("train_features","test_features")},
                   matches_original={k:new["files"][k]==expected["files"][k] for k in ("train_features","test_features")})
    (ROOT / "bank_audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    prepare()
