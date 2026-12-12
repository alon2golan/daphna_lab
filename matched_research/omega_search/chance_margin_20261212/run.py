"""Reuse the frozen U-Herding acquisition and scoring code, substituting only omega."""
from pathlib import Path
import hashlib
import importlib.util
import sys


HERE=Path(__file__).resolve().parent
# The original study imports a different top-level 'weights'. Keep our
# formula private and the original study's import path unmodified.
_spec=importlib.util.spec_from_file_location("conditional_margin",HERE/'weights.py')
_formula=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_formula)
ARMS,check,project=_formula.ARMS,_formula.check,_formula.project
PARENT=HERE.parent/'class_mass_transport_20261212'
EVALUATOR=HERE.parent/'graph_variance_weight_20261211/evaluate.py'


def verify():
    for path,pin in [(PARENT/'run_mass.py','caa3463b92d3d5421bd6ad262bce0bf3ce74c2aaae23121885c211ec4ae40c9c'),
                     (PARENT/'mass_projection.py','56bfe9a039124e588b091a9c16cbd0186577151b9029a8fc300d5f23c80a4012'),
                     (EVALUATOR,'9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pin,path
    assert check()


def main(bank,idx,scope='screen'):
    verify()
    assert bank in ('byol','simclr','imagenet50') and scope in ('screen','full')
    sys.path[:]=[str(PARENT)]+[v for v in sys.path if Path(v).resolve()!=HERE]
    import run_mass as base
    from weights import target_weights
    assert callable(target_weights)
    if scope=='screen' and str(idx)=='check':
        print('Import paths and parent pins checked')
        return
    base.ROOT,base.ARMS,base.check,base.project=HERE,ARMS,check,project
    # Leave the source order alone for the ImageNet50 loader, which omits the last human condition.
    base.t.CASES=base.CASES
    cases=base.CASES[:-1] if bank=='imagenet50' else base.CASES
    case=sorted(cases,key=lambda c:c not in ('clean','cifar100n'))[int(idx)]
    if scope=='screen':
        base.run(bank,case)
    spec=importlib.util.spec_from_file_location('original_native_grid',EVALUATOR)
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.ROOT,ev.METHODS=HERE,('uherding_replay',*ARMS)
    for method in ev.METHODS:
        ev.fit(bank,method,case,scope)


if __name__=='__main__':
    main(*sys.argv[1:])
