"""Run the frozen 0.85 ImageNet50 graph on all eight synthetic label vectors."""
import sys
from otherball import run


def jobs():
    for family in ("sym","asym"):
        for rate in (20,30,40,50):
            for method in ("cross_pc","regret_pc"):
                yield "imagenet50",family+str(rate),"pc_r085",method


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:
        from tasks import HERE
        assert (HERE/"ballnoise.txt").read_text().splitlines()==[" ".join(row) for row in jobs()]
        run(int(sys.argv[1]),"ballnoise")
