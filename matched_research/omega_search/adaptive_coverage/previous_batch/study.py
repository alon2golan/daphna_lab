"""Choose between two measured final batches from labels bought one round earlier."""
from pathlib import Path

import numpy as np
import torch

import native
import paired_fork
from native import worker
from nearest import write


ROOT = Path(__file__).resolve().parent


def main():
    plan = worker.checked_plan(native.GRID)
    prov = worker.source.read(native.GRID / "inputs/provenance.json")
    np.testing.assert_array_equal(np.load(prov["files"]["train.labels"]), np.load(native.HUMAN / "clean.npy"))
    if (worker.a.manifests.file_hash(native.HUMAN / "human.npy") != native.HUMAN_HASH
            or native.HUMAN_HASH != plan["noises"]["cifar100n"]["observed_sha256"]):
        raise ValueError("Unmatched official human labels")
    arrays, eligible, cfg = worker.load_data(native.GRID, plan)
    features = worker.a.unit_features(arrays["train.features"][eligible])
    output = []
    for c in native.CONDITIONS:
        ref = paired_fork.reference(c)
        noise = plan["noises"][c]
        for b in paired_fork.BUDGETS:
            with np.load(ref / f"query_{b//100:02d}.npz") as current:
                acquired = current["previous_local_rows"]
            with np.load(ref / f"query_{b//100-1:02d}.npz") as previous:
                prior, latest = previous["previous_local_rows"], previous["local_indices"]
            np.testing.assert_array_equal(acquired, np.r_[prior, latest])
            if len(np.unique(acquired)) != b-100 or len(latest) != 100:
                raise ValueError("Invalid archived U-Herding prefix")
            oracle = worker.AcquiredOracle(noise["observed_path"], eligible, noise["observed_sha256"])
            known = oracle.query(eligible[prior])
            checkpoint = torch.load(ref / f"calibration_{len(prior):04d}/best.pt", map_location="cpu", weights_only=True)
            classifier = worker.a.model.MLPClassifierTorch(features.shape[1], 256, cfg.MODEL.NUM_CLASSES)
            classifier.load_state_dict(checkpoint["state_dict"])
            classifier.eval()
            with torch.no_grad():
                pred_head = classifier(torch.from_numpy(features[latest])).argmax(dim=1).numpy()
            nearest = (features[latest] @ features[prior].T).argmax(axis=1)
            pred_nn = known[nearest]
            observed = oracle.query(eligible[latest])
            head_correct = int(np.count_nonzero(pred_head == observed))
            nn_correct = int(np.count_nonzero(pred_nn == observed))
            output.append(dict(condition=c, budget=b, seed=0, annotation_sha256=noise["observed_sha256"],
                               shared_prefix=worker.study.membership_key(eligible[acquired], np.r_[known, observed]),
                               last_batch=len(latest), head_correct=head_correct, one_nn_correct=nn_correct,
                               chosen="uherding" if head_correct>nn_correct else "hard_endpoint",
                               fixed="hard_endpoint" if len(acquired)<1000 else "uherding"))
    write(ROOT / "choices.csv", output)
    print(len(output), "decisions using ordinary purchased labels")


if __name__ == "__main__":
    main()
