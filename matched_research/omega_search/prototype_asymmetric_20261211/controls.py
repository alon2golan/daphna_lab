"""Apply the existing stronger readouts to the same asymmetric training labels."""
import sys
from pathlib import Path

import numpy as np

from measure import ROOT, maxhead

PROJECT = ROOT.parent
maxhead.t.CASES = ("clean", "asym20", "asym30", "asym40", "asym50", "cifar100n")


def graph(bank):
    sys.path.insert(0, str(PROJECT / "prototype_diffusion_control_20261211"))
    import diffusion

    def inputs(name):
        x, test, samples, eligible, order, seen, hashes = maxhead.native_archive(name)
        cases = [(0, c, y, hashes[c], maxhead.t.BUDGETS) for c, y in seen.items()]
        return x, test, samples["official_test"][1], eligible, order, cases

    diffusion.inputs = inputs
    diffusion.ROOT = ROOT / "diffusion"
    diffusion.ROOT.mkdir(exist_ok=True)
    diffusion.score(bank)


def readouts(bank):
    import importlib.util

    source = PROJECT / "prototype_readout_controls_20261211" / "controls.py"
    if maxhead.t.sha(source) != "137f7ec5403dfbbb501b9fe148447f25e431f6deb4b16264f353fd49aeaa718e":
        raise ValueError("Changed same-label control code")
    spec = importlib.util.spec_from_file_location("asym_same_label_controls", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT / "same_labels"
    module.ROOT.mkdir(exist_ok=True)
    module.run(bank)

    sys.path.insert(0, str(PROJECT / "graph_variance_weight_20261211"))
    from evaluate import partial_image_npc
    # The evaluator also configures the archive reader for its own wider study.
    maxhead.t.CASES = ("clean", "asym20", "asym30", "asym40", "asym50", "cifar100n")
    run, src, view, eligible, annotation, seen, truth = maxhead.t.archive(bank)
    train = np.load(view / "train_features.npy", mmap_mode="r")
    test = np.load(view / "test_features.npy", mmap_mode="r")
    frozen = maxhead.t.original(False)
    mean = train.mean(axis=0)
    simple = frozen["unit"](train - mean), frozen["unit"](test - mean)
    rows = []
    for case, (_, digest) in annotation.items():
        for method in ("npc", "weighted_npc"):
            if bank == "imagenet50" and not (run / case / method / "summary.json").is_file():
                history = partial_image_npc(run, src, case, method, eligible, seen[case])
            else:
                history = maxhead.t.historical(run, src, bank, case, method, eligible, seen[case], digest)
            for budget, (ids, labels, record, _) in history.items():
                pred = frozen["predict"](*simple, ids, labels, euclidean=True)
                rows.append(dict(bank=bank, condition=case, seed=0, budget=budget, annotation_sha256=digest,
                                 method=method + "_retained_simple", test_count=len(truth),
                                 fit_sha256=record["fit_inputs_sha256"],
                                 retained_key=maxhead.membership(eligible[ids], labels),
                                 accuracy=100 * np.mean(pred == truth)))
    maxhead.write_csv(ROOT / bank / "npc_retained_simple.csv", rows)


if __name__ == "__main__":
    {"graph": graph, "heads": readouts}[sys.argv[1]](sys.argv[2])
