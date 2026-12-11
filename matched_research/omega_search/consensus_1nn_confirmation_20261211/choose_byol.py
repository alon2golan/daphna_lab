"""Run the frozen consensus-target selector against the original BYOL archive."""
import hashlib
import json
from pathlib import Path

import numpy as np

import select_targets as frozen

ROOT=Path(__file__).resolve().parent
P=Path("/cs/labs/daphna/tomn/projects")
SOURCE=P/"cifar100_covsplit_20261208/byol"
RAW_SHA="31f8c13336b52bd31cca6c21abf9dc4ecc39d13283243d4dc6581a8206fffb4f"


def link(target,source):
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        target.symlink_to(source.resolve(),target_is_directory=source.is_dir())
    if target.resolve()!=source.resolve():
        raise ValueError("Changed frozen source")


if __name__=="__main__":
    if hashlib.sha256(Path(frozen.__file__).read_bytes()).hexdigest()!="8374725ad2dd67aa8127bed2964421ae0ecc2c77e0ef87773f72991b86805965":
        raise ValueError("Changed consensus selector")
    old=json.loads((SOURCE/"plan.json").read_text())
    geom=Path(old["geometry"])
    archive=ROOT/"geometry_source"
    if json.loads((geom/"geometry.json").read_text())["files"]["rbf"]["sha256"]!=RAW_SHA:
        raise ValueError("Different raw Gaussian reference")
    link(archive/"geometry/rbf.npy",geom/"rbf.npy")
    link(archive/"geometry/cache/first.npy",P/"cifar100_broadcast_margin_20261129/sparse/cache/first.npy")
    link(archive/"inputs",SOURCE/"inputs")
    eligible=np.load(SOURCE/"inputs/eligible.npy")
    val_path=SOURCE/"inputs/partitions/validation_indices.npy"
    if hashlib.sha256(val_path.read_bytes()).hexdigest()!=old["input_sha256"]["partitions/validation_indices.npy"]:
        raise ValueError("Changed validation partition")
    val=np.load(val_path)
    if len(eligible)!=45000 or len(val)!=5000 or np.intersect1d(eligible,val).size or len(np.unique(np.r_[eligible,val]))!=50000:
        raise ValueError("Validation rows overlap the eligible acquisition bank")
    frozen.ARCHIVE={"byol":archive}
    frozen.ROOT=ROOT
    frozen.select("byol")
    audit=json.loads((ROOT/"byol/audit.json").read_text())
    if audit["archived_rbf_sha256"]!=RAW_SHA or not audit["raw_raw_first100_exact"]:
        raise ValueError("Changed frozen Gaussian archive or first 100")
