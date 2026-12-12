"""Score independent completed histories with both original frozen-feature readouts."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LIB = HERE.parent.parent
sys.path.insert(0, str(LIB / "relative_density_weight_20261212"))
import score as native
sys.path.insert(0, str(LIB))
from paired_acquisition_scores import KEY, compare, summarize, write

ARMS = ["directional_pc", "directional_max", "shuffled_pc", "shuffled_max"]


def assess(arm):
    parent = "probcover" if arm.endswith("_pc") else "maxherding"
    rows, x, test, truth, cases = native.data("cifar")
    train_unit, test_unit = native.unit(x), native.unit(test)
    ref = native.original_checks("cifar")
    ref = ref[ref.method.eq(parent)].set_index(native.KEY)
    fitter = native.build_fitter("cifar", x, test, truth)
    base = np.load(native.DATA / "orders" / (parent + ".npy"))
    clean, digest = cases["clean", 0]
    check = fitter(base[:100], clean[base[:100]])
    control = ref.loc[("clean", 0, 0, 100, "mlp", digest, len(truth))]
    np.testing.assert_allclose(check, control.accuracy, atol=1e-6, rtol=0)
    assert control.membership_key == native.membership(rows[base[:100]], clean[base[:100]])
    (HERE / (arm + "_readout.json")).write_text(json.dumps(dict(clean_100=check, archived=control.accuracy,
       parent=parent, membership=control.membership_key), indent=2) + "\n")
    path = HERE / (arm + "_scores.csv")
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["condition"], r["budget"], r["metric"]): r for r in records}
    assert len(done) == len(records)
    while len(done) < len(cases) * 18:
        old = len(done)
        for (case, draw), (y, sha) in cases.items():
            source = HERE / "orders" / f"{case}_{arm}.npz"
            if not source.exists():
                continue
            with np.load(source) as saved:
                ids = saved["local"]
                np.testing.assert_array_equal(saved["rows"], rows[ids])
                np.testing.assert_array_equal(saved["known"], y[ids])
            assert len(np.unique(ids)) == len(ids) and len(ids) % 100 == 0
            np.testing.assert_array_equal(ids[:100], base[:100])
            new_budgets = [b for b in range(100, len(ids)+1, 100) if (case,b,"one_nn") not in done
                           or (b in native.CENTER and (case,b,"mlp") not in done)]
            if not new_budgets:
                continue
            winners = native.nearest_order("cifar", train_unit, test_unit, ids)
            for b in new_budgets:
                chosen = ids[:b]
                membership = native.membership(rows[chosen], y[chosen])
                for metric in (["one_nn", "mlp"] if b in native.CENTER else ["one_nn"]):
                    key = (case,b,metric)
                    if key in done:
                        assert membership == done[key]["membership_key"]
                        continue
                    match = (case,draw,0,b,metric,sha,len(truth))
                    value = 100*np.mean(y[winners[b]] == truth) if metric == "one_nn" else (
                        ref.loc[match].accuracy if b == 100 else fitter(chosen, y[chosen]))
                    if b == 100:
                        native_key = (case, draw, 0, b, "mlp", sha, len(truth))
                        assert ref.loc[native_key].membership_key == membership
                        np.testing.assert_allclose(value, ref.loc[match].accuracy, atol=1e-6, rtol=0)
                    row = dict(zip(native.KEY, match), method=arm, membership_key=membership, accuracy=value)
                    records.append(row)
                    done[key] = row
                    write(pd.DataFrame(records), path)
            print(arm, case, max(new_budgets), len(records), flush=True)
        if old == len(done):
            time.sleep(5)


def wide(frame):
    columns = KEY + ["draw", "method"]
    out = frame.assign(bank="fresh_simclr").pivot(index=columns, columns="metric", values="accuracy").reset_index()
    for metric in ("one_nn", "mlp"):
        if metric not in out:
            out[metric] = float("nan")
    return out


def report():
    measured = list(HERE.glob("*_scores.csv"))
    if not measured:
        return
    scores = wide(pd.concat([pd.read_csv(path) for path in measured]))
    controls = wide(native.original_checks("cifar"))
    own = {m: [m.replace("directional", "shuffled")] for m in ARMS[:2]}
    paired = compare(scores, controls, ARMS[:2], own)
    if len(paired):
        write(paired, HERE / "paired.csv")
        write(summarize(paired), HERE / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=[*ARMS, "report"])
    arm = parser.parse_args().arm
    report() if arm == "report" else assess(arm)
