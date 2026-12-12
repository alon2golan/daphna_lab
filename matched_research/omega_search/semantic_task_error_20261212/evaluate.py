"""Evaluate frozen angular orders with the existing native heads and cosine 1NN."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from acquire import BUDGETS, DATA, HERE, STL_DATA, sha, unit
from score import CENTER, KEY, build_fitter, data, membership, nearest_order, original_checks, save

ARMS = tuple(f"{space}_{parent}" for parent in ("probcover","maxherding") for space in ("graph","raw"))


def main(bank, arm):
    out = HERE / bank
    parent = arm.split("_", 1)[1]
    baseline_dir = (DATA if bank == "cifar" else STL_DATA) / "orders"
    parent_path = baseline_dir / (parent + ".npy")
    candidate_path = out / (arm + ".npy")
    geom = json.loads((out / "geometry.json").read_text())
    assert geom["parents"][parent]["unit_replay"] == geom["arms"][arm]["first_100_equal"] * 14 == 1400
    assert sha(parent_path) == geom["parents"][parent]["reference_sha256"]
    assert sha(candidate_path) == geom["arms"][arm]["order_sha256"]
    parent_order, candidate = np.load(parent_path), np.load(candidate_path)
    np.testing.assert_array_equal(parent_order[:100], candidate[:100])
    ids, x, test, truth, cases = data(bank)
    base = original_checks(bank)
    control = base[base.method.eq(parent)].set_index(KEY)
    member_column = "membership_key" if bank == "cifar" else "membership_sha256"
    raw, ztest = unit(x), unit(test)
    near = nearest_order(bank, raw, ztest, candidate)
    base_near = nearest_order(bank, raw, ztest, parent_order)
    records = []
    for (case, draw), (y, digest) in cases.items():
        for b in BUDGETS:
            key = (case, draw, 0, b, "one_nn", digest, len(truth))
            actual_parent = 100 * np.mean(y[base_near[b]] == truth)
            np.testing.assert_allclose(actual_parent, control.loc[key].accuracy, rtol=0, atol=1e-6)
            actual = 100 * np.mean(y[near[b]] == truth)
            records.append(dict(method=arm, **dict(zip(KEY,key)), accuracy=actual,
                                membership_key=membership(ids[candidate[:b]], y[candidate[:b]])))
    save(out / (arm + "_nearest.csv"), pd.DataFrame(records))
    print(bank, arm, "all 1NN outcomes and original parent verified", flush=True)
    del near, base_near, raw, ztest
    fit = build_fitter(bank, x, test, truth)
    clean, draw = next(k for k in cases if k[0] == "clean")
    y, digest = cases[clean, draw]
    initial = candidate[:100]
    clean_reference = control.loc[(clean,draw,0,100,"mlp",digest,len(truth))]
    first = fit(initial, y[initial])
    np.testing.assert_allclose(first, clean_reference.accuracy, rtol=0, atol=1e-6)
    assert membership(ids[initial],y[initial]) == clean_reference[member_column]
    receipt = dict(parent=parent, source_order=sha(parent_path), order=sha(candidate_path),
                   budget=100, clean_original=float(clean_reference.accuracy), clean_replay=first,
                   first_membership=membership(ids[initial],y[initial]))
    (out / (arm + "_replay.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    dest = out / (arm + "_native.csv")
    native = pd.read_csv(dest).to_dict("records") if dest.exists() else []
    done = {tuple(r[k] for k in KEY):r for r in native}
    for (case, draw), (y, digest) in cases.items():
        for b in CENTER:
            key = (case, draw, 0, b, "mlp", digest, len(truth))
            selected = candidate[:b]
            membership_key = membership(ids[selected], y[selected])
            if key in done:
                assert done[key]["membership_key"] == membership_key and done[key]["method"] == arm
                continue
            ref = control.loc[key]
            if b == 100:
                assert ref[member_column] == membership_key
                acc = float(ref.accuracy)
                provenance = "identical original native fit, checked membership"
            else:
                acc = fit(selected, y[selected])
                provenance = "candidate native fit"
            native.append(dict(method=arm, **dict(zip(KEY,key)), membership_key=membership_key,
                               accuracy=acc, provenance=provenance))
            save(dest, pd.DataFrame(native))
        print(bank, arm, case, draw, "native complete", flush=True)
    assert len(native) == len(CENTER)*len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", choices=("cifar","stl"))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    main(args.bank, args.arm)
