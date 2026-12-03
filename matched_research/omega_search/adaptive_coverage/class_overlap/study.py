"""One-batch interventions from a verified U-Herding prefix and its calibrated model."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

import native
import paired_fork
from native import worker
from overlap import support_weights
from selector import Continuation
from weight import radius_graph


ROOT = Path(__file__).resolve().parent
METHODS = ("class_overlap_support", "sorted_overlap_support")
DETAILS = ("temperature", "max_margin_difference", "mean_overlap_weight", "mean_sorted_weight")


def select(index):
    condition = native.CONDITIONS[index]
    plan = worker.checked_plan(ROOT)
    arrays, eligible, cfg = worker.load_data(ROOT, plan)
    features = worker.a.unit_features(arrays["train.features"][eligible])
    noise = plan["noises"][condition]
    oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
    answered = np.empty(0, dtype=np.int64)
    observations = np.empty(0, dtype=np.int64)
    reference = paired_fork.reference(condition)
    first = np.load(paired_fork.CACHE/"first.npy")
    gmeta = worker.source.read(Path(plan["geometry"])/"geometry.json")["files"]["rbf"]["sha256"]
    if worker.source.read(paired_fork.CACHE/"cache.json")["rbf_sha256"] != gmeta:
        raise ValueError("Gaussian coverage cache does not match the baseline")
    with np.load(paired_fork.PC/"verified.npz") as proof, np.load(paired_fork.PC/"edges.npz") as original:
        if str(proof["edge_sha"]) != worker.a.manifests.file_hash(paired_fork.PC/"edges.npz"):
            raise ValueError("Original fixed-radius graph changed")
        graph = radius_graph(original["edges"], len(eligible))
    edges = graph.tocoo()
    for budget in paired_fork.BUDGETS:
        with np.load(reference/f"query_{budget//100:02d}.npz") as old:
            prefix, expected = old["previous_local_rows"], old["local_indices"]
            weights, temperature = old["weights"], float(old["temperature"].item())
        np.testing.assert_array_equal(prefix[:100], first)
        if len(prefix) != budget-100:
            raise ValueError("Unexpected U-Herding prefix length")
        np.testing.assert_array_equal(prefix[:len(answered)], answered)
        observations = np.r_[observations, oracle.query(eligible[prefix[len(answered):]])]
        answered = prefix
        observed = observations
        calibration = reference/f"calibration_{len(prefix):04d}"
        checkpoint = torch.load(calibration/"best.pt", map_location="cpu", weights_only=True)
        head = worker.a.model.MLPClassifierTorch(features.shape[1], 256, cfg.MODEL.NUM_CLASSES).to("cuda")
        head.load_state_dict(checkpoint["state_dict"])
        _, heldout = worker.study.calibration_split(len(prefix))
        logits = worker.evaluate.logits(head, features)
        validation_logits = worker.evaluate.logits(head, features[prefix[heldout]])
        verified_temperature, _ = worker.study.calibrate(validation_logits, observed[heldout])
        if verified_temperature != temperature:
            raise ValueError("Temperature no longer matches the purchased holdout")
        p = softmax(logits.astype(np.float64)/temperature, axis=1)
        recovered = worker.study.margin_weights(p)
        np.testing.assert_allclose(recovered, weights, rtol=2.5e-4, atol=1.5e-4)
        open_targets = graph[prefix].getnnz(axis=0) == 0
        aligned, confidence = support_weights(p, edges.row, edges.col, open_targets)
        details = dict(temperature=temperature, max_margin_difference=np.max(np.abs(recovered-weights)),
                       mean_overlap_weight=aligned.mean(), mean_sorted_weight=confidence.mean())
        for method, omega in (("uherding", weights), (METHODS[0], aligned), (METHODS[1], confidence)):
            state = Continuation(paired_fork.CACHE)
            for i in prefix[len(first):]:
                state.add(i)
            new, _ = state.query(omega)
            if method == "uherding":
                np.testing.assert_array_equal(new, expected)
                continue
            path = ROOT/"prefixes"/condition/method
            path.mkdir(parents=True, exist_ok=True)
            worker.study.save_npz(path/f"{budget}.npz", prefix=eligible[prefix], chosen=eligible[new],
                                  original=eligible[expected], **details)
        print(condition, budget, details, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare","select","fit","collect"))
    cli.add_argument("index", type=int, nargs="?")
    args = cli.parse_args()
    native.ROOT = paired_fork.ROOT = ROOT
    native.METHODS = METHODS
    if args.stage == "prepare":
        native.prepare()
    elif args.stage == "select":
        select(args.index)
    elif args.stage == "fit":
        paired_fork.fit(args.index, diagnostic_fields=DETAILS)
    else:
        paired_fork.collect()
