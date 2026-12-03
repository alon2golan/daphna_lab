"""Join frozen next-batch choices to the two actually measured interventions."""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
KEY = ["condition", "budget", "seed", "shared_prefix", "annotation_sha256"]


def main():
    choices = pd.read_csv(ROOT / "choices.csv")
    arms = pd.read_csv(ROOT.parent / "agreement_mix/pairs.csv")
    hard = arms[arms.method.eq("hard_endpoint")]
    data = choices.merge(hard, on=KEY, validate="one_to_one")
    if len(data)!=30 or len(choices)!=30 or data.last_batch.ne(100).any():
        raise ValueError("Incomplete purchased-label comparison")
    for metric in ("mlp", "one_nn"):
        for decision in ("chosen", "fixed"):
            data[decision+"_"+metric] = np.where(data[decision].eq("uherding"), data["u_"+metric], data[metric])
        for ref, column in (("u","u_"+metric), ("h",metric), ("fixed","fixed_"+metric)):
            data[metric+"_minus_"+ref] = (data["chosen_"+metric]-data[column]).round(6)
    data.to_csv(ROOT/"pairs.csv", index=False)
    for family, cell in [("all", data), ("symmetric", data[data.condition.str.startswith("sym")]),
                         ("asymmetric", data[data.condition.str.startswith("asym")])]:
        print(family, len(cell), cell.chosen.value_counts().to_dict())
        for ref in ("u", "h", "fixed"):
            delta = cell["mlp_minus_"+ref]
            print(ref, round(delta.mean(),4), "wins", (delta>0).sum(), "ties", (delta==0).sum())


if __name__ == "__main__":
    main()
