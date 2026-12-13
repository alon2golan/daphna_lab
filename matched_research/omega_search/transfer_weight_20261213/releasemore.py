"""Repeat the strongest measured multiclass variant and its two-class ablation."""
import sys

from releasecheck import HERE,run


def jobs():
    for kind in ("rest","adjusted"):
        for s in (1,2):
            yield "imagenet50","clean",str(s),kind+"_release"


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:
        assert (HERE/"releasemore.txt").read_text().splitlines()==[" ".join(r) for r in jobs()]
        run(int(sys.argv[1]),"releasemore")
