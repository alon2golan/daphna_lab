"""Run the authors' Weighted NPC on exactly the four small-budget episodes."""

import argparse
from pathlib import Path

import run_official as npc
from fresh import WRAPPER_SHA

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=int, choices=range(21))
    p.add_argument("work", type=Path)
    p.add_argument("official", type=Path)
    a = p.parse_args()
    if npc.file_sha256(Path(npc.__file__)) != WRAPPER_SHA:
        raise ValueError("The original NPC wrapper changed")
    npc.BUDGETS = (100, 200, 300, 400)
    seed = 80 + a.task // 7
    condition = npc.CONDITIONS[a.task % 7]
    out = a.work.resolve() / "weighted_low" / f"{condition}_s{seed}"
    original = npc.official_cli

    def low_weighted(release, argv):
        args = list(argv)
        args[args.index("--al") + 1] = "weighted_npc"
        args[args.index("--num_episodes") + 1] = "4"
        npc.write_json(out / "actual_cli.json", args)
        return original(release, args)

    npc.official_cli = low_weighted
    npc.run(
        argparse.Namespace(
            condition=condition,
            seed=seed,
            smoke=False,
            inputs=a.official / "inputs",
            output=out,
            upstream=a.official
            / f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}",
        )
    )
