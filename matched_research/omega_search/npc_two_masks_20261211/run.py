import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from two_masks import install

P = Path("/cs/labs/daphna/tomn/projects")
SOURCE = P/"cifar100_published_controls_45k_20261129"
ROOT = Path(__file__).resolve().parent
CASES = ["clean", "sym20", "sym30", "sym40", "sym50", "cifar100n"]
BUDGETS = tuple(range(100,1401,100))


def run(cond):
    code = SOURCE / "code/run.py"
    if hashlib.sha256(code.read_bytes()).hexdigest() != "d247450bda885e06bdf69096110292878fea0085d49ce3aaf8ce362869a9c40e":
        raise ValueError("Reference driver changed")
    spec = importlib.util.spec_from_file_location("published_base",code)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.verify(Path(base.npc.__file__),base.WRAPPER_SHA)
    full = np.load(base.OFFICIAL / "inputs/train_targets.npy")
    np.testing.assert_array_equal(full, np.load(base.HUMAN / "clean.npy"))
    base.verify(base.HUMAN/"human.npy",base.HUMAN_SHA)
    if (ROOT/"inputs").resolve() != (SOURCE/"inputs").resolve():
        raise ValueError("Different reference inputs")
    ids = np.load(SOURCE / "inputs/global_rows.npy")
    np.testing.assert_array_equal(np.load(SOURCE/"inputs/cifar100n.npy"), np.load(base.HUMAN/"human.npy")[ids])
    base.WORK, base.TASKS = ROOT, [(cond,"npc")]
    native_run, native_cli = base.npc.run, base.npc.official_cli
    def bounded(args):
        base.npc.BUDGETS = BUDGETS
        return native_run(args)
    def same_pipeline(official, argv):
        args = list(argv)
        args[args.index("--num_episodes")+1] = "14"
        install(official, ROOT / ("masks_"+cond+".json"))
        return native_cli(official,args)
    base.npc.run, base.npc.official_cli = bounded, same_pipeline
    base.run(0)
    own = ROOT / "runs" / cond / "npc"
    ref = SOURCE / "runs" / cond / "npc"
    if not (ref/"fits/00100/global_history.npz").exists():
        raise ValueError("Missing archived native reference")
    with np.load(own/"fits/00100/global_history.npz") as a, np.load(ref/"fits/00100/global_history.npz") as b:
        for field in ("global_rows","observed_labels","kept"):
            np.testing.assert_array_equal(a[field], b[field])
    baseline = json.loads((ref/"fits/00100/paired_metrics.json").read_text())
    measured = json.loads((own/"fits/00100/paired_metrics.json").read_text())
    for key in ("released_linear", "one_nn_all", "one_nn_kept"):
        np.testing.assert_allclose(measured[key], baseline[key], rtol=0, atol=1e-6)


if __name__ == "__main__":
    run(CASES[int(sys.argv[1])])
