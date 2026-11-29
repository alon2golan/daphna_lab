"""Run the frozen takeover rule on unused 5,000-row pools and independent noise draws."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "unit_risk"))
from risk_only import risk_weight, run


def load_script(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_provider = load_script("matched_noise", HERE.parent / "unit_risk/replicate.py").make_provider
takeover_weight = load_script("takeover_weight", HERE / "pilot.py").weights
METHODS = ("maxherding", "bootstrap", "risk_only", "takeover", "takeover_uniform")
SEEDS = (20261209, 20261210)


def new_weight(method, similarity, acquired, observed):
    if method == "risk_only":
        return risk_weight(method, similarity, acquired, observed)
    return takeover_weight(method, similarity, acquired, observed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "archive", "human"):
        p.add_argument(name, type=Path)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    provider = make_provider(args.bank, args.archive, args.seed, args.output.with_suffix(".json"))
    run(args.bank, args.archive, args.human, args.seed, args.output, methods=METHODS,
        extra_weight=new_weight, synthetic_labels=provider)
