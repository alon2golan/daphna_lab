"""Produce paired, verified all-label ProbCover test accuracies."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECTS=Path("/cs/labs/daphna/tomn/projects")
ROOT=PROJECTS/"cifar100_probcover_all_20261202"
INPUT=PROJECTS/"cifar100_published_controls_45k_20261129/inputs"
CONDITIONS=("cifar100n","sym30","asym50","sym50","clean","asym30","sym20","asym20","sym40","asym40")


def key(rows,labels):
    h=hashlib.sha256()
    for a in (rows,labels):
        v=np.ascontiguousarray(a,dtype=np.int64)
        h.update(str(v.shape).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def collect():
    with np.load(ROOT/"verified.npz") as gate:
        base=gate["local_indices"]
    eligible=np.load(INPUT/"global_rows.npy")
    meta=json.loads((INPUT/"inputs.json").read_text())
    output=[]
    for c in CONDITIONS:
        source=meta["annotations"][c]
        answers=np.load(source["full"])[eligible]
        for method in ("probcover","additive_probcover"):
            d=ROOT/"runs"/c/method
            if not (d/"history.npz").exists(): continue
            with np.load(d/"history.npz") as h:
                local,global_rows,observed=h["local_indices"],h["global_rows"],h["observed_labels"]
            if len(local)!=2000 or len(np.unique(local))!=2000: raise ValueError(d)
            np.testing.assert_array_equal(eligible[local],global_rows)
            np.testing.assert_array_equal(answers[local],observed)
            np.testing.assert_array_equal(local[:100],base[:100])
            if method=="probcover": np.testing.assert_array_equal(local,base)
            with (d/"metrics.csv").open() as f: rows=list(csv.DictReader(f))
            if [int(r["budget"]) for r in rows]!=list(range(100,2001,100)): raise ValueError(d)
            for row in rows:
                b=int(row["budget"])
                if ((row["condition"],row["method"],row["annotation_sha256"],int(row["test_count"]),int(row["seed"])) !=
                    (c,method,source["full_sha256"],10000,0) or key(global_rows[:b],observed[:b])!=row["membership_key"]):
                    raise ValueError((d,b))
                output.append(row)
    if output:
        temp=ROOT/"one_nn.csv.pending"
        with temp.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(output)
        temp.replace(ROOT/"one_nn.csv")
    print(len(output),"verified all-label checkpoints")


if __name__=="__main__":
    collect()
