"""Exercise the pinned NPC loop on a tiny exact graph and a deterministic mock AUM response."""
import ast
from copy import deepcopy
from types import SimpleNamespace as Box
from pathlib import Path
from contextlib import redirect_stdout
import io
import json
import sys
import tempfile
import numpy as np
import pandas as pd
from intervention import patch,target_weight


def test(pin):
    tree=ast.parse(pin.read_text())
    orig=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='select_samples')
    env=dict(np=np,deepcopy=deepcopy,logger=Box(info=lambda msg:None))
    exec(compile(ast.Module(body=[orig],type_ignores=[]),str(pin),'exec'),env)
    original=env['select_samples']
    n=112
    A=np.eye(n,dtype=bool)
    # Rejected 0,1 both see 100 and 102. Alternative 101 sees three novel targets.
    for i,j in [(0,100),(1,100),(0,102),(1,102),(100,102),(100,103),(100,104),
                (101,105),(101,106),(101,107)]:
        A[i,j]=A[j,i]=True
    graph=pd.DataFrame(dict(zip(('x','y'),np.where(A))))
    np.testing.assert_array_equal(target_weight(graph,[0,1],n),np.rint(1e6/(1+A[:2].sum(0))))
    m=Box(cfg=Box(NOISE=Box(FILTERING_FN='aum'),MODEL=Box(NUM_CLASSES=100),
                  ACTIVE_LEARNING=Box(NOISE_DROPOUT=False)),
          delta_scheduler=Box(current_delta=.65,update_delta=lambda *a,**k:.65),
          relevant_indices=np.arange(n),budget_size=1,_divide_budget=lambda:[1],
          full_graph=graph,l_set_clean=[],l_set_noisy=list(range(100)),u_set=np.arange(100,n),
          lnl_obj=Box(identify_noisy_samples=lambda **k:(np.ones(101,bool),None,None),
          is_clean=np.ones(n,bool),calc_noise_metrics=lambda *a:(0.,)*9))
    with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
        path=Path(tmp)/'trace.json'
        weighted=patch(original,path,.65)
        control=original(m)[0]
        actual=weighted(m)[0]
        assert control.item()==100 and actual.item()==101,(control,actual)
        assert json.loads(path.read_text())[0]['rejected']==100
        m.l_set_noisy=[]
        m.u_set=np.arange(n)
        for seed in range(15):
            np.random.seed(seed)
            vanilla=original(m)[0]
            np.random.seed(seed)
            np.testing.assert_array_equal(vanilla,weighted(m)[0])
        m.l_set_clean=list(range(100))
        m.u_set=np.arange(100,n)
        for seed in range(15):
            np.random.seed(seed)
            vanilla=original(m)[0]
            np.random.seed(seed)
            np.testing.assert_array_equal(vanilla,weighted(m)[0])
    print("Original and patched NPC cold start/tie replay verified. Only the weighted choice changed.")


if __name__=='__main__':test(Path(sys.argv[1]))
