"""Retry the missing BYOL path once and finish prespecified clean checks."""
import sys
from tasks import HERE, SCREEN
from symmetric import scores


def jobs():
    yield "stress",6,"screen","byol","cross_release"
    yield "blend",0,"full","imagenet50","blend_release"
    yield "stress",4,"full","byol","calreg_pc"
    yield "stress",5,"full","simclr","calreg_pc"


def run(i):
    row=list(jobs())[i]
    assert (HERE/"followup.txt").read_text().splitlines()[i].split()==list(map(str,row))
    family,index,scope,bank,method=row
    task=(HERE/(family+".txt")).read_text().splitlines()[index].split()
    assert task[-3:]==[bank,"clean",method]
    path=HERE/bank/"native"/("clean_"+method+".csv")
    if scope=="full":
        before=scores(path)
        assert set(SCREEN)<=set(before)
    if family=="stress":
        import stress
        stress.run(index,scope)
    else:
        import blend
        blend.run(index,scope)
    after=scores(path)
    if scope=="full":assert len(after)==14 and all(after[k]==v for k,v in before.items())
    else:assert set(SCREEN)<=set(after)


if __name__=="__main__":
    if len(sys.argv)==1:
        for row in jobs():print(*row)
    else:run(int(sys.argv[1]))
