"""Apply the existing local readout to the original AUM-retained asymmetric histories."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / name) for name in (
    "prototype_maxherding_20261211", "graph_variance_weight_20261211",
    "prototype_prior_diffusion_20261212")]
import maxhead
from evaluate import partial_image_npc
from original import bank_geometry


def main(bank):
    archive = maxhead.t
    archive.CASES = ("clean", "asym20", "asym30", "asym40", "asym50", "cifar100n")
    run, src, _, eligible, annotations, seen, truth = archive.archive(bank)
    geometry, pin = bank_geometry(bank)
    train, test = geometry["local"]
    assert len(train) == len(eligible)
    predict = archive.original(False)["predict"]
    rows = []
    for case, (_, digest) in annotations.items():
        if bank == "imagenet50" and not (run / case / "npc/summary.json").is_file():
            history = partial_image_npc(run, src, case, "npc", eligible, seen[case])
        else:
            history = archive.historical(run, src, bank, case, "npc", eligible, seen[case], digest)
        for budget, (ids, labels, record, _) in history.items():
            predictions = predict(train, test[:len(truth)], ids, labels, euclidean=False)
            rows.append(dict(bank=bank, condition=case, budget=budget, seed=0,
                             annotation_sha256=digest, geometry_sha256=pin,
                             retained_key=maxhead.membership(eligible[ids], labels),
                             fit_sha256=record["fit_inputs_sha256"], npc_original=record["accuracy"],
                             local=100*np.mean(predictions == truth)))
    assert len(rows) == 14*len(annotations)
    maxhead.write_csv(ROOT / bank / "asymmetric_readout.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1])
