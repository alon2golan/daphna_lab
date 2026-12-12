"""Use identical annotation loaders and unmodified classifiers on the saved selected rows."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
METHODS = ('unit_tuned','shared_tuned','delegate_tuned')
HELPER = HERE.parent/'provisional_agreement_20261212'


def verify(path, pin):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pin, path


def run(stage, bank, index):
    verify(HELPER/'measure.py', 'c91edaba1ae624235a4e9008f265d4131993537699a8024acbd82f2766e3b6d5')
    verify(HERE.parent/'graph_variance_weight_20261211/evaluate.py','9286d9f853fa15b75eb79875519d78ee8469046c4c3b2988b96348dd0a38f92a')
    sys.path.insert(0,str(HELPER))
    import measure
    measure.ROOT, measure.METHODS = HERE, METHODS
    grid = measure.load_evaluator()
    if stage=='prepare':
        measure.prepare(grid,bank)
    else:
        assert stage in ('screen','full')
        order = sorted(grid.cases(bank),key=lambda c:c not in ('clean','cifar100n'))
        method,condition = [(m,c) for c in order for m in METHODS][index]
        grid.fit(bank,method,condition,stage)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
