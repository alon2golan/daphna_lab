"""Build and audit source reuse and completed/partial paper-control tables."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
CASES=("clean","sym20","sym30","sym40","sym50","cifar100n")
FIELDS="bank method condition budget seed annotation_sha256 mlp membership_key provenance".split()


def write(path,rows):
    with path.with_suffix(".pending").open("w") as out:
        w=csv.DictWriter(out,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    path.with_suffix(".pending").replace(path)


def main():
    seeds=[]; visible={}
    def read(source,bank=None,rename=None,include=None):
        with source.open() as f:
            for a in csv.DictReader(f):
                a["bank"]=bank or a["bank"];a["budget"]=int(a["budget"])
                if a["condition"] not in CASES or a["budget"]>1400 or int(a["seed"])!=0:continue
                if include and a["method"] not in include:continue
                a["method"]=(rename or {}).get(a["method"],a["method"])
                a["provenance"]=str(source.relative_to(BASE))
                a={k:a[k] for k in FIELDS}; seeds.append(a)
                if a["method"] in ("released_uherding","typiclust","pc_calibrated"):
                    visible[(a["bank"],a["method"],a["condition"],a["budget"])]=a
    read(BASE/"balanced_coverage_20261211/pilot_accuracy.csv",include={"pc_calibrated"})
    read(BASE/"adaptive_coverage/published_uherding/accuracy.csv","byol",{"released_uherding_byol":"released_uherding"})
    read(BASE/"adaptive_coverage/partition/published_typiclust/accuracy.csv","byol")
    for b in ("byol","simclr","imagenet50"):
        read(BASE/f"adaptive_coverage/split_20261208/exports/{b}/accuracy.csv",b,include={"maxherding","probcover","uherding"})
    write(ROOT/"reuse.csv",seeds)
    for path in sorted(ROOT.glob("*/output/*.csv")):
        for a in csv.DictReader(path.open()):
            a["budget"]=int(a["budget"])
            k=(a["bank"],a["method"],a["condition"],a["budget"])
            if k in visible:
                old=visible[k]
                assert old["membership_key"]==a["membership_key"] and abs(float(old["mlp"])-float(a["mlp"]))<1e-6
            visible[k]=a
    for bank in ("byol","simclr","imagenet50"):
        verified={(r["condition"],int(r["budget"]),int(r["seed"])):r["annotation_sha256"]
                  for r in csv.DictReader((BASE/"prototype_transfer_20261211"/bank/"accuracy.csv").open())}
        for (b,method,c,budget),r in visible.items():
            if b!=bank:continue
            assert verified[c,budget,int(r["seed"])]==r["annotation_sha256"]
            assert len(r["membership_key"])==64 and 0<=float(r["mlp"])<=100
    write(ROOT/"accuracy.csv",[visible[k] for k in sorted(visible)])
    print(len(seeds),"verified archive entries;",len(visible),"visible paper controls")

if __name__=="__main__":main()
