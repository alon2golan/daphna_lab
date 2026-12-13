"""Read sealed histories on Phoenix. Export counts and hashes, without features or IDs."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path("/cs/labs/daphna/tomn/projects")
STUDY=ROOT/"transfer_weight_20261213"
OLD=ROOT/"co_coverage_20261212"


def membership(rows,y):
    h=hashlib.sha256()
    for a in rows,y:
        x=np.ascontiguousarray(a,dtype=np.int64)
        h.update(str(x.shape).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def collect():
    for bank in ("byol","simclr","imagenet50","barlow","moco"):
        new=bank in ("barlow","moco")
        archive=STUDY/"other" if new else OLD
        source=json.loads((archive/bank/"evaluation_manifest.json").read_text())
        with ((STUDY/"other" if new else STUDY)/"archive_native.csv").open() as f:
            ref={(r["method"],int(r["budget"])):r["membership_key"] for r in csv.DictReader(f)
                 if r["bank"]==bank and r["seed"]=="0" and r["condition"]=="clean"}
        ypath,pin=source["annotations"]["clean"]
        assert hashlib.sha256(Path(ypath).read_bytes()).hexdigest()==pin
        labels=np.load(ypath)
        for m,control in (("cross_pc","probcover"),("cross_max","maxherding")):
            candidate=archive/bank/"evaluation/orders/clean"/(m+".npz")
            if not candidate.exists() and new:continue
            if new:
                geometry=Path(source["source"])/"orders/geometry"
            else:
                geometry=ROOT/"prototype_maxherding_20261211/confirmation/2026121201"/bank/"orders/sym20"
            with np.load(geometry/(control+".npz")) as p:base=p["rows"][:1400]
            with np.load(candidate) as a:
                alt=a["rows"]
                np.testing.assert_array_equal(labels[alt],a["known"])
            assert len(set(base))==len(set(alt))==1400
            np.testing.assert_array_equal(base[:100],alt[:100])
            with (archive/bank/"nearest"/f"clean_{m}.csv").open() as f:
                expected={int(r["budget"]):r["membership_key"] for r in csv.DictReader(f)}
            for b in range(100,1401,100):
                a,p=alt[:b],base[:b]
                common=len(np.intersect1d(a,p))
                assert (common==b)==(b==100)
                assert ref[control,b]==membership(p,labels[p])
                assert expected[b]==membership(a,labels[a])
                yield dict(bank=bank,condition="clean",seed=0,annotation_sha256=pin,method=m,parent=control,budget=b,
                           membership_key=expected[b],parent_key=ref[control,b],shared_images=common,
                           different_images=b-common,classes=len(np.unique(labels[a])),parent_classes=len(np.unique(labels[p])))


if __name__=="__main__":
    rows=list(collect())
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
