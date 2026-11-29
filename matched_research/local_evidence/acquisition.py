"""Run released NPC with a single target-weight change or the released Weighted NPC control."""
import argparse
import inspect
import textwrap
from pathlib import Path

import run_official as npc
from fresh import WRAPPER_SHA


def install_target_weights(arm):
    from pycls.al.npc import NPC
    original = NPC.select_samples
    source = textwrap.dedent(inspect.getsource(original))
    begin = "initial_l_set_clean = np.arange(len(self.l_set_clean))"
    degree = "degrees = np.bincount(cur_df.x, minlength=len(self.relevant_indices))"
    if source.count(begin) != 1 or source.count(degree) != 1:
        raise ValueError("Pinned acquisition expression changed")
    source = source.replace(begin, "target_degree = np.bincount(self.full_graph.y, minlength=len(self.relevant_indices))\n    " + begin)
    weight = {"credit": "1.0 / target_degree[cur_df.y]", "support": "target_degree[cur_df.y]"}[arm]
    source = source.replace(degree, f"degrees = np.bincount(cur_df.x, weights={weight}, minlength=len(self.relevant_indices))")
    namespace = {}
    exec(compile(source, "<released NPC with inverse target degree>", "exec"), original.__globals__, namespace)
    NPC.select_samples = namespace["select_samples"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=int, choices=range(21))
    p.add_argument("work", type=Path)
    p.add_argument("official", type=Path)
    p.add_argument("arm", choices=("credit", "support", "weighted"))
    p.add_argument("--first-seed", type=int, default=77)
    args = p.parse_args()
    if npc.file_sha256(Path(npc.__file__)) != WRAPPER_SHA:
        raise ValueError("NPC adapter checksum changed")
    condition, seed = npc.CONDITIONS[args.task % 7], args.first_seed + args.task // 7
    call = npc.official_cli
    def cli(release, argv):
        if args.arm != "weighted":
            install_target_weights(args.arm)
        else:
            argv = list(argv)
            arg = argv.index("--al") + 1
            if argv[arg] != "npc":
                raise ValueError("Unexpected reference selection flag")
            argv[arg] = "weighted_npc"
        return call(release, argv)
    npc.official_cli = cli
    run = args.work.resolve() / args.arm / f"{condition}_s{seed}"
    npc.run(argparse.Namespace(condition=condition, seed=seed, smoke=False,
        inputs=args.official / "inputs", output=run,
        upstream=args.official / f"active_learning_with_label_noise-{npc.UPSTREAM_COMMIT}"))
    npc.write_json(run / "intervention.json", dict(arm=args.arm, seed=seed, condition=condition,
                   entry_sha256=npc.file_sha256(Path(__file__).resolve()),
                   actual_al="weighted_npc" if args.arm == "weighted" else "npc",
                   target_weight={"credit": "1/full_target_degree", "support": "full_target_degree",
                                  "weighted": "released weighted NPC"}[args.arm]))
