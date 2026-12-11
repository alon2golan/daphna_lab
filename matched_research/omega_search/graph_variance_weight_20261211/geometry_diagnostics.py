"""Post-selection class coverage and exact symmetric-noise expectation for static 1NN orders."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STATIC = ("maxherding", "probcover", "pc_calibrated", "typiclust", "spectral_max", "spectral_pc", "spectral_direct")
PARENTS = {"spectral_max":"maxherding", "spectral_pc":"probcover"}


def digest(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def run(inputs):
    accuracy = pd.read_csv(ROOT / "accuracy.csv")
    archived = accuracy[accuracy.condition.eq("clean") & accuracy.seed.eq(0)]
    coverage, expected, hardware = [], [], []
    for bank in ("byol", "simclr", "imagenet50"):
        audit = json.loads((ROOT/bank/"order_audit.json").read_text())
        classes = audit["classes"]
        table = archived[archived.bank.eq(bank)].pivot(index="budget", columns="method", values="one_nn")
        for m in STATIC:
            path = inputs/bank/"evaluation/orders/clean"/(m+".npz")
            if not path.is_file():
                continue
            with np.load(path) as data:
                order, labels = data["local"], data["known"]
            assert len(order) == len(np.unique(order)) == len(labels) == 1400
            assert np.all((labels>=0) & (labels<classes))
            if m in audit["orders"]:
                assert digest(order)==audit["orders"][m]["sha256"]
            local_name = {"spectral_max":"gv_maxherding", "spectral_pc":"gv_probcover",
                          "spectral_direct":"direct_vopt"}.get(m,m)
            local_path = Path("/private/tmp/gv-full-simclr-20261211/orders") / (local_name+".npy")
            replica = np.load(local_path) if bank=="simclr" and local_path.exists() else None
            for b in range(100,1401,100):
                prop = np.bincount(labels[:b], minlength=classes) / b
                coverage.append(dict(bank=bank,method=m,budget=b,classes_seen=np.count_nonzero(prop),
                                     effective_classes=1/np.dot(prop,prop),total_classes=classes))
                if replica is not None:
                    hardware.append(dict(bank=bank,method=m,budget=b,
                                         shared_images=len(np.intersect1d(order[:b],replica[:b])),
                                         same_position=int(np.count_nonzero(order[:b]==replica[:b]))))
        for m,parent in PARENTS.items():
            if m not in table:
                continue
            for ref, names in ((parent,[parent]),("best_static_four",list(STATIC[:4]))):
                valid=table[[m,*names]].dropna()
                for b,row in valid.iterrows():
                    best=row[names].idxmax()
                    for rate in (20,30,40,50):
                        p=rate/100
                        slope=1-p*classes/(classes-1)
                        expected.append(dict(bank=bank,candidate=m,reference=ref,reference_at_budget=best,
                                             budget=b,noise_percent=rate,clean_gain_pp=row[m]-row[best],
                                             expected_gain_pp=slope*(row[m]-row[best])))
    for name, rows in (("class_coverage",coverage),("expected_symmetric",expected),("hardware_overlap",hardware)):
        if rows:
            pd.DataFrame(rows).to_csv(ROOT/(name+".csv"),index=False,float_format="%.6f")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived_order_root",type=Path)
    run(parser.parse_args().archived_order_root)
