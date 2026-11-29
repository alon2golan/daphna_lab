"""Run the original NPC adapter on a new, independent corruption/trajectory seed."""
import argparse
from pathlib import Path

import run_official as npc

WRAPPER_SHA = "d5db57a7116111953ffdaa046b9f6369b6f6682f0fd02cbc04511330631db6b4"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(21))
    parser.add_argument("work", type=Path)
    parser.add_argument("official", type=Path)
    parser.add_argument("--first-seed", type=int, default=77)
    args = parser.parse_args()
    if npc.file_sha256(Path(npc.__file__)) != WRAPPER_SHA:
        raise ValueError("Released NPC adapter changed")
    condition = npc.CONDITIONS[args.task % 7]
    seed = args.first_seed + args.task // 7
    npc.run(argparse.Namespace(
        condition=condition, seed=seed, smoke=False, inputs=args.official / "inputs",
        upstream=args.official / f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}",
        output=args.work / "runs" / f"{condition}_s{seed}"))
