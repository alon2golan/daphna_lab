"""Recover finished NPC acquisition prefixes when released AUM stops at an empty mask."""
import argparse
from pathlib import Path
import numpy as np


def recover(root, c):
    eligible = np.load(root/"inputs/eligible.npy")
    oracle = np.load(root/"inputs"/(c+".npy"))
    previous = np.array([], dtype=int)
    fits = root/"npc_reference"/c/"npc"/"fits"
    for b in range(100, 2001, 100):
        folder = fits/f"{b:05d}"
        if not (folder/"baseline_result.json").exists():
            break
        with np.load(folder/"fit_inputs.npz") as data:
            local, known = data["acquired_indices"], data["observed_labels"]
        assert local.shape == (b,) and len(np.unique(local)) == b
        assert local.min() >= 0 and local.max() < len(eligible)
        np.testing.assert_array_equal(previous, local[:-100])
        np.testing.assert_array_equal(known, oracle[eligible[local]])
        previous = local
    assert 0 < len(previous) < 2000
    dest = root/"orders"/c/"npc.partial.npz"
    tmp = dest.with_suffix(".pending.npz")
    np.savez(tmp, local=previous, rows=eligible[previous], known=oracle[eligible[previous]])
    tmp.replace(dest)
    print("Recovered", len(previous), "labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("condition")
    args = parser.parse_args()
    recover(Path(__file__).resolve().parent, args.condition)
