"""Additional published readouts, each using the identical MaxHerding label set."""
import sys
from pathlib import Path

import numpy as np
import torch

P = Path("/cs/labs/daphna/tomn/projects")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(P / "prototype_maxherding_20261211"))
import maxhead as study


def run(bank):
    data = study.tiny() if bank == "tinyimagenet" else study.native_archive(bank)
    x, test, samples, eligible, order, observations, hashes = data
    frozen = study.t.original(False)
    unit, predict = frozen["unit"], frozen["predict"]
    z, v = unit(x), unit(test)
    mu = z.mean(axis=0, dtype=np.float64)
    centered = (unit(z-mu).astype(np.float32), unit(v-mu).astype(np.float32))
    pt = (unit(np.sqrt(x+1e-6)), unit(np.sqrt(test+1e-6))) if x.min() >= 0 and test.min() >= 0 else None
    similarity = torch.from_numpy(v.astype(np.float32)) @ torch.from_numpy(z[order[:1400]].astype(np.float32)).T
    records = []
    for budget in range(100, 1401, 100):
        ids = order[:budget]
        values, ranked = similarity[:, :budget].topk(min(200, budget), dim=1, largest=True, sorted=True)
        weights = (values / .07).exp()
        for case, obs in observations.items():
            labels = obs[ids]
            gathered = torch.from_numpy(labels.astype(np.int64))[ranked]
            classes = 200 if bank == "tinyimagenet" else 50 if bank == "imagenet50" else 100
            totals = torch.zeros((len(v), classes), dtype=weights.dtype)
            totals.scatter_add_(1, gathered, weights)
            pred = {"wu_weighted_knn":totals.argmax(dim=1).numpy(),
                    "centered_angular":predict(*centered, ids, labels)}
            if pt is not None:
                pred["hu_pt_ncm"] = predict(*pt, ids, labels, euclidean=True)
            for split, (rows, truth) in samples.items():
                for name, predictions in pred.items():
                    micro, macro = study.accuracy(predictions[rows], truth)
                    records.append(dict(bank=bank, sample=split, condition=case, budget=budget,
                                        seed=0, annotation_sha256=hashes[case], method=name,
                                        membership_key=study.membership(eligible[ids], labels), accuracy=macro,
                                        overall=micro, test_count=len(truth)))
    dest = ROOT / bank
    dest.mkdir(exist_ok=True)
    study.write_csv(dest / "accuracy.csv", records)
    print(bank, len(records), "verified readouts", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
