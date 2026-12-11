"""Run the frozen original three same-purchase readouts with each verified noise draw."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent.parent/"prototype_readout_controls_20261211/controls.py"
PIN = "137f7ec5403dfbbb501b9fe148447f25e431f6deb4b16264f353fd49aeaa718e"


def main(bank):
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == PIN
    spec = importlib.util.spec_from_file_location("original_max_control_heads", SOURCE)
    ctrl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctrl)
    source = ctrl.study.native_archive(bank)
    _, _, _, eligible, order, _, _ = source
    hist = hashlib.sha256(eligible[order].astype("<i8").tobytes()).hexdigest()
    for draw in [2026121201,2026121202]:
        folder = ROOT/str(draw)/bank
        audit = json.loads((folder/"manifest.json").read_text())
        assert audit["draw"] == draw and audit["bank"] == bank and hist == audit["orders"]["maxherding"]
        observed = {}
        for c, name in audit["noise_paths"].items():
            path = Path(name)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == audit["annotations"][c]
            observed[c] = np.load(path)[eligible]
        ctrl.study.native_archive = lambda _: (*source[:5], observed, audit["annotations"])
        ctrl.ROOT = ROOT/"readout_controls"/str(draw)
        ctrl.ROOT.mkdir(parents=True,exist_ok=True)
        ctrl.run(bank)


if __name__ == "__main__":
    main(sys.argv[1])
