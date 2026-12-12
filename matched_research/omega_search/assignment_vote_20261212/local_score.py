"""Reuse the fixed evaluator, checking cold accuracy against each arm's own selector."""
import inspect
from pathlib import Path
import sys
from assignment import ARMS,PARENTS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'prototype_jackknife_20261212'))
import score

if __name__=='__main__':
    score.ROOT=HERE/'fresh_simclr';score.METHODS=ARMS;score.report=lambda *args:None
    original=inspect.getsource(score.run)
    cold='(refs.method=="maxherding")'
    assert original.count(cold)==1
    source=original.replace(cold,'(refs.method==PARENTS[method.rsplit("_",1)[1]])')
    ns=dict(score.__dict__,PARENTS=PARENTS)
    exec(compile(source,score.__file__,'exec'),ns)
    ns['run']()
