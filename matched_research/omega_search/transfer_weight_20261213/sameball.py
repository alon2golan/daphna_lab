"""Finish the two weight ablations at the 1NN-selected plain radius."""
import sys
from tasks import HERE, CASES
from stress import link,extend


def jobs():
    for case in CASES:
        for bank in ("imagenet50","byol"):
            if bank=="imagenet50" and case=="cifar100n":continue
            for arm in ("regret_pc","joint_pc"):
                yield "radius_product_20261212",bank,case,arm


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:
        i=int(sys.argv[1])
        study,bank,case,arm=list(jobs())[i]
        root=HERE/"sameball"
        link(HERE.parent/study/"archive_native.csv",root/"archive_native.csv")
        link(HERE/bank/"evaluation_manifest.json",root/bank/"evaluation_manifest.json")
        extend(i,"sameball",tuple(jobs()),root)
