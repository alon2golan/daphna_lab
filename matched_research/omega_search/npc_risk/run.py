"""Reuse the 45k published-control runner and change exactly one NPC degree expression."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
from rule import install

BASE=Path("/cs/labs/daphna/tomn/projects")
REFERENCE=BASE/"cifar100_published_controls_45k_20261129"
WORK=BASE/"cifar100_npc_bootstrap_weight_45k_20261129"
TASKS=[("cifar100n","risk_only"),("sym50","risk_only"),("cifar100n","additive"),("sym50","additive"),
       ("asym50","risk_only"),("sym30","risk_only"),("asym50","additive"),("sym30","additive")]


def module(path,name,sha):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError(f"Wrong source {path}")
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(index):
    cond,mode=TASKS[index]
    published=module(REFERENCE/"code/run.py","published","d247450bda885e06bdf69096110292878fea0085d49ce3aaf8ce362869a9c40e")
    weights=module(WORK/"code/weights.py","backup_weights","b1691b5cb2dc26c072434e7be627a8d11f9783417279b63ec17d62c6ecb29deb")
    published.verify(Path(published.npc.__file__),published.WRAPPER_SHA)
    evidence=json.loads((WORK/"code/verification.json").read_text())
    if not evidence["zero_mass_fallback"] or [r["match_count"] for r in evidence["checks"]] != [100,100]:
        raise ValueError("Missing verified identity replay")
    geo=published.read(published.STOCK/"plan.json")
    directory=Path(geo["geometry"])
    sha=hashlib.sha256((directory/"geometry.json").read_bytes()).hexdigest()
    if sha!=geo["geometry_ready"] or sha!=(directory/"READY").read_text().strip():
        raise ValueError("Geometry manifest changed")
    meta=published.read(directory/"geometry.json")
    matrix=np.load(directory/meta["files"]["rbf"]["file"],mmap_mode="r")
    if matrix.shape!=(45000,45000) or matrix.dtype!=np.float32:
        raise ValueError("Nonmatching RBF")
    published.WORK=WORK/mode
    if (published.WORK/"inputs").resolve()!=REFERENCE/"inputs":
        raise ValueError("Different input bank")
    published.TASKS=[(cond,"npc")]
    npc=published.npc
    cli=npc.official_cli
    def use_risk(official,argv):
        install(matrix,weights.target_weights,mode)
        return cli(official,argv)
    npc.official_cli=use_risk
    write=npc.write_json
    def label(path,data):
        if path.name=="paired_metrics.json":
            data=dict(data,method="npc_"+mode)
            if data["budget"]==100:
                own=path.parent/"global_history.npz"
                ref=REFERENCE/"runs"/cond/"npc/fits/00100/global_history.npz"
                # Labels only depend on condition. With zero initial acquisitions,
                # both conditions share the same first 100 chosen rows and draws.
                if not ref.exists():
                    ref=REFERENCE/"runs/cifar100n/npc/fits/00100/global_history.npz"
                with np.load(own) as a,np.load(ref) as b:
                    np.testing.assert_array_equal(a["global_rows"],b["global_rows"])
        write(path,data)
    npc.write_json=label
    published.run(0)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=int,choices=range(len(TASKS)))
    run(p.parse_args().index)
