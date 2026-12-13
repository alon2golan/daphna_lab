"""Freeze the acquisition histories to extend, preserving their parent directories."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANKS = ("byol","simclr","imagenet50")
CASES = ("clean","cifar100n")
FAMILIES = ("rawjoint","cross","joint","regret")
SCREEN = (100,400,800,1400)
GRID = tuple(range(100,1401,100))


def cells():
    for case in CASES:
        for family in FAMILIES:
            for parent in ("max","pc"):
                for bank in BANKS:
                    if bank == "imagenet50" and case == "cifar100n":
                        continue
                    arm = f"{family}_{parent}"
                    study = {"joint_pc":"coverage_margin", "regret_pc":"prototype_regret",
                             "regret_max":"prototype_regret"}.get(arm,"co_coverage")
                    yield study+"_20261212",bank,case,arm


if __name__ == "__main__":
    import csv
    tasks=[]
    for study,bank,case,arm in cells():
        path = HERE.parent/study/bank/"native"/f"{case}_{arm}.csv"
        with path.open() as f:
            b = tuple(sorted(int(r["budget"]) for r in csv.DictReader(f)))
        assert b in (GRID, SCREEN), path
        if b != GRID:
            tasks.append(" ".join((study,bank,case,arm)))
    print("\n".join(tasks))
