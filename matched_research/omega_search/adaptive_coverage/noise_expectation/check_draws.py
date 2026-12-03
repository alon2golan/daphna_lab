"""Verify the simulated study's original noise vectors against native accuracy."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
keys = ["condition", "budget", "method"]
frames = [
    pd.read_csv(STUDY.parent/"results/accuracy.csv").query('method=="maxherding"'),
    pd.read_csv(STUDY.parent/"all_label/probcover_native.csv").query('method=="probcover"'),
    pd.read_csv(STUDY/"support/one_nn.csv").query('method=="uncovered_support"'),
    pd.read_csv(STUDY/"projected_coverage/one_nn.csv"),
    pd.read_csv(STUDY/"first_batch/one_nn.csv"),
]
native = pd.concat(frames, ignore_index=True)[keys+["annotation_sha256","one_nn"]]
actual = pd.read_csv(HERE/"draw_observed.csv")
paired = actual.merge(native, on=keys, validate="many_to_one").merge(
    native.rename(columns={"method":"reference","one_nn":"baseline"}),
    on=["condition","budget","reference","annotation_sha256"], validate="many_to_one")
if len(paired) != len(actual) or paired.groupby(["condition","method","reference"]).size().ne(17).any():
    raise ValueError("Incomplete native replay of shared annotation draws")
np.testing.assert_allclose(paired.actual_pp, paired.one_nn-paired.baseline, rtol=0, atol=1e-8)
summary = pd.read_csv(HERE/"draw_probabilities.csv")
if (len(summary)*17 != len(actual) or not set(summary.draws) == {1,4096}
        or not summary.prob_pass.between(0,1).all() or not (summary.prob_pass<=summary.prob_14_wins).all()):
    raise ValueError("Incomplete or inconsistent full-curve probabilities")
print(len(actual), "original noise-vector differences and", len(summary), "win probabilities checked")
