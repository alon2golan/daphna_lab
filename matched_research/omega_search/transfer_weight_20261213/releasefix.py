"""Resume only the four confirmed setup failures of array 32951515."""
import sys
from releasecheck import HERE,run

FAILED=(0,1,4,5)

if __name__=="__main__":
    if len(sys.argv)==1:
        for j in FAILED:print(j)
    else:
        pos=int(sys.argv[1])
        original=FAILED[pos]
        assert (HERE/"releasefix.txt").read_text().splitlines()[pos]==str(original)
        old=(HERE/"logs"/f"releasecheck-32951515_{original}.log").read_text()
        assert "FileNotFoundError:" in old and "/acquire/" in old and "fresh acquisition" not in old
        run(original)
