"""Read previously measured released U-Herding scores; this script performs no evaluation."""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/cs/labs/daphna/tomn/projects/prototype_paper_controls_20261211")
METHOD = "released_uherding"
BANKS = ("simclr", "imagenet50")
CASES = ("clean", "sym20", "sym30", "sym40", "sym50", "cifar100n")
BUDGETS = set(range(100, 1401, 100))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archives = json.loads((ROOT/"release_order_audit.json").read_text())
    out = []
    for bank in BANKS:
        for case in CASES if bank == "simclr" else CASES[:-1]:
            audit = next(a for a in archives if (a['bank'],a['condition']) == (bank,case))
            folder = ROOT/bank
            order = folder/"orders"/case/(METHOD+".npz")
            assert digest(order)==audit["order_sha256"] and len(audit['history_sha256'])==14
            rows = list(csv.DictReader((folder/"output"/(case+"_"+METHOD+".csv")).open()))
            assert len(rows)==len(BUDGETS) and {int(r["budget"]) for r in rows}==BUDGETS
            for row in rows:
                assert row["annotation_sha256"]==audit["annotation_sha256"] and int(row["seed"])==0
                assert (row["method"],row["bank"],row["condition"])==(METHOD,bank,case)
                key = row["membership_key"]; budget=int(row["budget"])
                if bank=="imagenet50":
                    cache=folder/"scores"/(key+".json")
                    if not cache.exists():
                        cache=ROOT.parent/"imagenet50_covsplit_20261208/scores"/(key+".json")
                    score=json.loads(cache.read_text())
                    nn,mlp,n=score["one_nn"],score["mlp"],score["test_count"]
                else:
                    cache=folder/"trajectories"/(case+"_"+METHOD)/f"budget_{budget:04d}/metrics.json"
                    score=json.loads(cache.read_text())
                    assert score["membership_key"]==key and score["annotation_budget"]==budget
                    nn,mlp,n=score["accuracy_1nn_percent"],score["classifier_accuracy_percent"],score["full_test_count"]
                assert abs(mlp-float(row["mlp"]))<.000001 and n==(2500 if bank=="imagenet50" else 10000)
                assert abs(nn*n/100-round(nn*n/100))<1e-6
                out.append(dict(bank=bank,method=METHOD,condition=case,budget=budget,seed=0,
                    annotation_sha256=row['annotation_sha256'],membership_key=key,one_nn=nn,mlp=mlp,
                    test_count=n,order_sha256=audit['order_sha256'],native_provenance=str(cache),
                    native_metrics_sha256=digest(cache)))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)


if __name__=="__main__":
    main()
