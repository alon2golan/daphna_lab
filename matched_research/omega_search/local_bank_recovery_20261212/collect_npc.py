"""Collect original Framework 2, AUM-kept 1NN and raw all-labeled 1NN by exact membership."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from archive_fingerprint import membership, unit
from reference_geometry import ROOT, sha
from npc_release import TMP, CASES, load_local


def collect(root, out, device):
    adapter = load_local()
    data = TMP/"byol"
    meta = json.loads((data/"manifest.json").read_text())
    row = np.load(data/"eligible_rows.npy")
    assert sha(data/"eligible_rows.npy") == meta["eligible_rows_sha256"]
    tx = unit(np.load(data/"test.npy")); xx=unit(np.load(data/"eligible.npy"))
    truth=np.load(data/"test_targets.npy")
    previous = pd.read_csv(out).to_dict("records") if out.exists() else []
    existing={(x["method"],x["condition"],x["budget"]):x for x in previous}
    results=[]
    for case in CASES:
        draw=0 if case in ("clean","cifar100n") else 2026121203
        ann=meta["annotations"][f"{case}_{draw}"]
        obs=np.load(data/f"observed_{case}_{draw}.npy")[row]
        for arm in ("npc","weighted_npc"):
            source=root/device/case/arm
            if not (source/"provenance.json").exists():continue
            receipt=json.loads((source/"provenance.json").read_text())
            assert receipt["annotation_sha256"]==ann and receipt["source_sha256"]==adapter.UPSTREAM_SOURCE_SHA256
            assert receipt["device"]==device and receipt["official_classifier"] and receipt["epochs"]==500
            last=np.empty(0,int)
            for path in sorted((source/"fits").glob("*/baseline_result.json")):
                result=json.loads(path.read_text())
                b=int(path.parent.name)
                assert result["budget"]==b and result["fit_inputs_sha256"]==sha(path.parent/"fit_inputs.npz")
                f=np.load(path.parent/"fit_inputs.npz")
                idx=f["acquired_indices"];y=f["observed_labels"];mask=f["base_keep"]
                assert len(idx)==len(np.unique(idx))==b and b==len(last)+100
                np.testing.assert_array_equal(idx[:len(last)],last)
                np.testing.assert_array_equal(y,obs[idx])
                assert mask.dtype==bool and mask.sum()==result["kept"] and mask.any()
                last=idx.copy()
                key=membership(row[idx],y)
                saved=existing.get((arm,case,b))
                if saved:
                    assert (saved["membership_key"],saved["prediction_sha256"])==(key,result["prediction_sha256"])
                    results.append(saved)
                    continue
                sim=xx[idx]@tx.T
                pred_all=y[sim.argmax(0)]
                pred_kept=y[mask][sim[mask].argmax(0)]
                results.append(dict(bank="CIFAR-100 solo-learn BYOL re-extraction",method=arm,condition=case,
                    seed=0,draw=draw,budget=b,acquired=b,kept=result["kept"],test_count=len(truth),
                    framework2_linear=result["accuracy"],one_nn_kept=100*np.mean(pred_kept==truth),
                    one_nn_all=100*np.mean(pred_all==truth),device=device,annotation_sha256=ann,
                    membership_key=key,kept_membership_key=membership(row[idx[mask]],y[mask]),
                    prediction_sha256=result["prediction_sha256"],fit_inputs_sha256=result["fit_inputs_sha256"]))
    if results:
        frame=pd.DataFrame(results).sort_values(["method","condition","budget"])
        tmp=out.with_suffix(".pending.csv")
        frame.to_csv(tmp,index=False,float_format="%.6f");tmp.replace(out)
        print(frame.groupby(["method","condition"]).agg(budgets=("budget","size"),latest=("budget","max")).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    name="byol_npc_"+("pilot_" if args.pilot else "")+args.device+".csv"
    collect(TMP/"npc_port_validation" if args.pilot else TMP/"byol/published_npc",ROOT/name,args.device)
