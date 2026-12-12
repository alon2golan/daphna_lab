"""Only replace the probabilities entering the original top-two U-Herding target weight."""
import hashlib
import inspect
from pathlib import Path
import types

import numpy as np

CASES=('clean','sym20','sym30','sym40','sym50','asym20','asym30','asym40','asym50','cifar100n')
ARMS=('projected_margin','ratio_margin')
PIN='048aa776af50a9a8f2e04401d401ca22f341ef2a0b238cdb0570f188b75b90dc'


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def project(probabilities,method):
    p=np.asarray(probabilities,dtype=np.float64)
    assert p.ndim==2 and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-10,rtol=0)
    initial=p.mean(0)
    if method=='uherding':
        return p,dict(iterations=0,class_error=float(np.max(np.abs(len(initial)*initial-1))))
    zeros=int(np.count_nonzero(p==0))
    if zeros:
        p=np.maximum(p,np.finfo(np.float64).tiny);p=p/p.sum(1,keepdims=True)
    if method not in ARMS:raise ValueError(method)
    n,c=p.shape
    v=np.ones(c)
    # Each iteration projects columns once, then puts the rows back on the probability simplex.
    # Factoring the scalings avoids rewriting the full matrix at every iteration.
    marginal=p.sum(0)
    for it in range(1,20001):
        v *= (n/c)/marginal
        v /= v.max()
        inv=1/(p@v)
        marginal=v*(p.T@inv)
        error=np.max(np.abs(marginal*c/n-1))
        if method=='ratio_margin' or error<=1e-7:break
    else:raise RuntimeError(f'Class marginal projection failed: {error}')
    q=(p*v)*inv[:,None]
    return q,dict(iterations=it,class_error=float(error),raw_class_error=float(np.abs(c*initial-1).max()),
                  min_raw_class_mass=float(initial.min()),max_raw_class_mass=float(initial.max()),zero_entries=zeros,
                  top_class_changes=int(np.count_nonzero(p.argmax(1)!=q.argmax(1))))


def native_posterior(evaluate,cpu=False):
    fn=evaluate.calibrated_margin
    path=Path(inspect.getfile(fn))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
    state={}
    scope=dict(fn.__globals__)
    def capture(x,axis):
        state['p']=evaluate.softmax(x,axis=axis)
        return state['p']
    scope['softmax']=capture
    if cpu:
        scope['logits']=lambda model,features:evaluate.logits(model,features,device='cpu')
        code=inspect.getsource(fn)
        assert code.count('"cuda"')==2
        exec(compile(code.replace('"cuda"','"cpu"'),str(path),'exec'),scope)
        captured=scope[fn.__name__]
    else:
        captured=types.FunctionType(fn.__code__,scope)
    def run(raw,unit,ids,known,cfg,folder):
        state.clear()
        weights,info=captured(raw,unit,ids,known,cfg,folder)
        p=state.pop('p')
        np.testing.assert_array_equal(weights,evaluate.study.margin_weights(p))
        assert p.shape==(len(raw),cfg.MODEL.NUM_CLASSES)
        return p,weights,info
    return run


def check():
    p=np.array([[.8,.2],[.3,.7]])
    # In a positive 2x2 doubly-stochastic matrix the diagonal entries coincide;
    # row/column scalings preserve the odds ratio.
    t=np.sqrt((.8*.7)/(.3*.2));t=t/(1+t)
    sol=np.array([[t,1-t],[1-t,t]])
    q,_=project(p,'projected_margin');np.testing.assert_allclose(q,sol,atol=1e-7)
    ratio,_=project(p,'ratio_margin')
    one=p/p.mean(0);one=one/one.sum(1,keepdims=True)
    np.testing.assert_allclose(ratio,one,atol=1e-12)
    for arm in ARMS:
        q,_=project(sol,arm);np.testing.assert_allclose(q,sol,atol=1e-12)
        z,_=project(np.array([[1.,0.],[1.,0.]]),arm);np.testing.assert_allclose(z,.5)
    return dict(analytical_2x2=True,balanced_identity=True,missing_numerical_column=True)
