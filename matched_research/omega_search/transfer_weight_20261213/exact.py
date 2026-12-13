"""Clean CIFAR adaptive U-Herding with cosine neighbor ranks before applying the RBF."""
import sys
from tasks import HERE

if __name__=="__main__":
    import stress
    import adaptive_weight
    adaptive_weight.check()
    bank=(HERE/"exact.txt").read_text().splitlines()[int(sys.argv[1])]
    assert bank in ("byol","simclr")
    stress.run(list(stress.jobs()).index(("released",bank,"clean","cross_release")))
