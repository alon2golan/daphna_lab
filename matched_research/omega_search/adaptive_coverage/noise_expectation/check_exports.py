"""Verify every realized noise-draw gap against the existing native 1NN tables."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ALL_LABEL = STUDY.parent / "all_label"
keys = ["method","condition","budget"]
herd = pd.read_csv(ALL_LABEL/"herding_paired.csv").query('metric=="one_nn"')
sources = [herd.rename(columns={"maxherding":"one_nn"}).assign(method="maxherding"),
           pd.read_csv(ALL_LABEL/"probcover_native.csv").query('method=="probcover"')]
for folder, method in (("support","uncovered_support"),("root_support","sqrt_uncovered_support"),
                       ("partition","partition_population"),("agreement_slope","rising_coverage_slope"),
                       ("probcover_ties","gaussian_tie_probcover")):
    sources.append(pd.read_csv(STUDY/folder/"one_nn.csv").query("method==@method"))
native = pd.concat(sources)[keys+["one_nn"]]
record = pd.read_csv(HERE/"budgets.csv")
found = record.merge(native,on=keys,validate="many_to_one")
found = found.merge(native.rename(columns={"method":"reference","one_nn":"ref_nn"}),
                    on=["reference","condition","budget"],validate="many_to_one")
if len(found)!=len(record) or len(found)!=2040:
    raise ValueError("Missing stored native checkpoint")
np.testing.assert_allclose(found.original_pp,found.one_nn-found.ref_nn,rtol=0,atol=1e-8)
curves = pd.read_csv(HERE/"curves.csv").set_index(["method","reference","condition"]).sort_index()
means = found.groupby(["method","reference","condition"])[["original_pp","expected_pp"]].mean().sort_index()
pd.testing.assert_index_equal(curves.index,means.index)
np.testing.assert_allclose(curves[means.columns],means,rtol=0,atol=1e-8)
print(f"{len(found)} archived 1NN differences and {len(curves)} complete curves verified")
