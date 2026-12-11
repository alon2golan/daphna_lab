"""Full-pool classifier U-Herding on the local STL-10 bank, with its own label history."""
import inspect
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from native import CHECKS, cached_fit, config, evaluate, study
from run import (BUDGETS, CACHE, CASES, DATA, ROOT, max_batch, membership_hash,
                 nearest_predictions, published_max, unit, vector)


def portable_margin():
    function = evaluate.calibrated_margin
    source = inspect.getsource(function)
    assert source.count('"cuda"') == 2
    namespace = dict(evaluate.__dict__)
    namespace["logits"] = lambda model, x: evaluate.logits(model, x, device="cpu")
    exec(compile(source.replace('"cuda"', '"cpu"'), inspect.getfile(function), "exec"), namespace)
    return namespace["calibrated_margin"]


def save_rows(rows, file):
    temp = file.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(temp, index=False, float_format="%.6f")
    temp.replace(file)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = config()
    margin = portable_margin()
    raw, test = [np.load(DATA / (name + "_features.npy")) for name in ("train", "test")]
    z, ztest = unit(raw), unit(test)
    zz = torch.from_numpy(z)
    truth = np.load(DATA / "test_targets.npy")
    rbf, original, adaptive = published_max()
    kernel = rbf.compute_kernel(zz, zz, 1., batch_size=1024).contiguous()
    first = max_batch(original, rbf, zz, kernel, np.empty(0, dtype=int), np.ones(len(z)))
    np.testing.assert_array_equal(first, np.load(CACHE / "orders/maxherding.npy")[:100])
    nearest_rows, native_rows = [], []
    for condition in CASES:
        torch.set_num_threads(2)
        y, annotation = vector(condition)
        state = CACHE / "orders" / ("uherding_" + condition + ".npy")
        selected = np.load(state) if state.exists() else first.copy()
        np.testing.assert_array_equal(selected[:100], first)
        while len(selected) < BUDGETS[-1]:
            with tempfile.TemporaryDirectory(dir=CACHE) as d:
                w, _ = margin(raw, z, selected, y[selected], cfg, Path(d) / "fit")
            batch = max_batch(adaptive, rbf, zz, kernel, selected, w)
            selected = np.r_[selected, batch]
            assert len(np.unique(selected)) == len(selected)
            temp = state.with_suffix(".pending.npy")
            np.save(temp, selected)
            temp.replace(state)
        nearest = nearest_predictions(z, ztest, selected)
        torch.set_num_threads(1)
        for b in BUDGETS:
            ids = selected[:b]
            key = membership_hash(ids, y[ids])
            assert key == study.membership_key(ids, y[ids])
            common = dict(method="uherding", condition=condition.split("_")[0], seed=0,
                          draw=-1 if condition == "clean" else int(condition.split("draw")[1]),
                          budget=b, annotation_sha256=annotation, test_count=len(truth), membership_sha256=key)
            nearest_rows.append(dict(**common, metric="one_nn", accuracy=100*np.mean(y[nearest[b]]==truth)))
            if b in CHECKS:
                result = cached_fit(ids, y[ids], raw, test, ztest, truth, cfg)
                native_rows.append(dict(**common, metric="mlp", accuracy=result["accuracy"]))
        save_rows(nearest_rows, ROOT / "u_nearest.csv")
        save_rows(native_rows, ROOT / "u_native.csv")
        print(condition, len(selected), "selected and scored", flush=True)


if __name__ == "__main__":
    main()
