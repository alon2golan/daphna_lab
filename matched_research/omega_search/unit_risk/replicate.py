"""Independent pool and noise draws for the risk-only weight replication."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from risk_only import risk_weight, run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "deep_al/tools"))
from noise_utils import cifar100_asymmetric_transition_matrix, load_cifar100_superclass_groups


def draw(clean, kind, rate, seed, groups):
    rng = np.random.default_rng(seed)
    out = clean.copy()
    if kind == "sym":
        changed = rng.choice(len(clean), int(rate * len(clean)), replace=False)
        alternatives = rng.integers(0, 99, size=len(changed))
        out[changed] = alternatives + (alternatives >= clean[changed])
    else:
        # The released NoisyDataset uses rng.choice with the full transition row.
        matrix = cifar100_asymmetric_transition_matrix(rate, groups).astype(np.float64)
        matrix /= matrix.sum(axis=1, keepdims=True)
        cdf = np.cumsum(matrix, axis=1)
        cdf /= cdf[:, -1:]
        out = np.sum(cdf[clean] <= rng.random(len(clean))[:, None], axis=1)
    return out


def make_provider(bank, archive, pool_seed, metadata):
    groups = load_cifar100_superclass_groups(bank / "superclasses.json")
    def labels(clean):
        result, record = {}, {}
        for kind in ("sym", "asym"):
            for percent in (20, 30, 40, 50):
                name = f"{kind}{percent}"
                if percent != 40:
                    archived = np.load(archive / "inputs" / f"{name}_observed.npy")
                    np.testing.assert_array_equal(draw(clean, kind, percent/100, 0, groups), archived)
                seed = int(np.random.SeedSequence([pool_seed, 1 if kind == "sym" else 2, percent])
                           .generate_state(1)[0])
                observed = draw(clean, kind, percent/100, seed, groups)
                record[name] = dict(noise_seed=seed, rate=float(np.mean(observed!=clean)),
                                    label_sha256=hashlib.sha256(observed.astype("<i8").tobytes()).hexdigest())
                result[name] = observed
        metadata.write_text(json.dumps(record, indent=2) + "\n")
        return result
    return labels


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "human"):
        p.add_argument(name, type=Path)
    p.add_argument("seed", choices=(20261202, 20261203), type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    provider = make_provider(args.bank, args.archive, args.seed, args.output.with_suffix(".json"))
    run(args.bank, args.archive, args.human, args.seed, args.output,
        methods=("maxherding", "bootstrap", "risk_only"), extra_weight=risk_weight, synthetic_labels=provider)
