"""Frozen rate, annotation, classifier, and cluster paths for the released-code validation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = Path("/cs/labs/daphna/tomn/projects")
ORIGINAL = PROJECT / "cifar100_released_weight_only_20261203"
PAPER = PROJECT / "cifar100_published_uherding_byol_20261203"
INPUTS = PROJECT / "cifar100_radius_confirmation_20261203"
HUMAN = PROJECT / "cifar100n_expansion_20261129/inputs"
HUMAN_SHA = "fbe91e5598e2311cdd78a17f0123c76b4000446c044027f5584f096597fe5319"
H = "released_uherding_support"
UNIT = "released_uherding_unit"
MARGIN = "released_uherding_byol"
METHODS = (MARGIN, H, UNIT)
HEADS = (101, 202)
CASES = ("asym20", "asym30", "asym50")
FIVE = (400, 800, 1200, 1600, 2000)
DRAWS = {101: 20261215, 202: 20261216}
HASHES = {
    (101, "asym20"): "73dc675a37ee47754b993f8bb398d33473bc260d93b8795259504652f7d65b87",
    (101, "asym30"): "28a388b9bafa2b6afcb69da372d1d0bb1666d77225bf8d655a0bf46e6a499e81",
    (101, "asym50"): "19615af33fd1770da3e381c91e9be034fa938e8f7055c85fd3f7d623a6851f02",
    (202, "asym20"): "353046d69c434f6c81092d0cc1e937301fa5753d839f9e736f9c4096f7a6c6cf",
    (202, "asym30"): "5481a357f1bdaa7a826f982cb5118821f814b0dade0efec053573dc8c2eb9395",
    (202, "asym50"): "dcadf8bc1f535554be912671208a46aace6ab580e1ee7600dd7095a61b289d4d",
}
TASKS = [(method, head, case) for head in HEADS for case in CASES for method in METHODS]


def acquisition(method, head):
    return ROOT / "acquisitions" / method / str(head)


def history(method, head, case):
    data = acquisition(method, head)
    return data / ("orders" if method == MARGIN else "certified") / f"{case}_{method}"
