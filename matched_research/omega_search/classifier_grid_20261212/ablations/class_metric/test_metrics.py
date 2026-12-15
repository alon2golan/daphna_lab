"""Compare the fast computation against explicit tiny covariance matrices and direct rankings."""
import numpy as np
import torch
from unittest.mock import patch

from class_rules import actions, RHO, metric
from experiment import unit, Data, ALL
from schema import METRIC


def check():
    rng = np.random.default_rng(42)
    for n in (1,2,5,30):
        x = unit(rng.normal(size=(n,13)))
        if n>2:
            x[1] = x[0]
        u = unit(x.sum(0))
        r = x-x.mean(0)
        z = r.T@r*13/n
        cov,inv = actions(x,u)
        np.testing.assert_allclose(cov,z@u,atol=1e-12)
        for rho,v in zip(RHO,inv):
            np.testing.assert_allclose(v,np.linalg.solve(np.eye(13)+rho*z,u),atol=1e-12)
    # Multiple budgets, two label conditions, missing classes, and a singleton.
    d = Data.__new__(Data)
    d.device,d.head,d.H,d.nv = 'cpu','L',4,21
    n,p = ALL[1],8
    d.orders = np.arange(n)[None,:]
    d.x = rng.normal(size=(n,p)).astype('float32')
    d.y = rng.integers(0,2,size=(1,2,n))
    d.y[0,:,0] = 2
    d.q = rng.normal(size=(40,p)).astype('float32')
    d.query = torch.tensor(unit(d.q))
    d.target = rng.integers(0,4,size=len(d.q))
    d.truth = torch.tensor(d.target)
    d.verified = False
    with patch("experiment.ALL",ALL[:2]):
        actual = metric(d,0)
    assert set(actual)=={k for k in METRIC if k.startswith('metric_L_')}
    q = unit(d.q.astype(float))
    for j in range(2):
        for h in (0,1):
            y = d.y[0,j,:ALL[h]]
            values = {}
            for c in range(3):
                x = unit(d.x[:len(y)][y==c].astype(float))
                u = unit(x.mean(0))
                r = x-x.mean(0)
                z = p*r.T@r/len(x)
                def add(tag,v):
                    values.setdefault('metric_L_'+tag,[]).append(v)
                add('cov',q@z@u)
                add('covm',q@(np.eye(p)+.1*z)@u)
                add('covs',q@(np.eye(p)+z)@u)
                add('covunit',q@unit(z@u))
                add('diagcov',q@(np.diag(z)*u))
                for i,rho in enumerate(RHO):
                    v = np.linalg.solve(np.eye(p)+rho*z,u)
                    add('prec'+str(i),q@v)
                    if rho==1:
                        add('precunit',q@unit(v))
                for tag,rho in zip('msb',(.1,1.,10.)):
                    a = np.linalg.inv(np.eye(p)+rho*np.diag(np.diag(z)))
                    add('dist'+tag,-.5*((q-u)@a*(q-u)).sum(1))
                    if rho<10:
                        add('diag'+tag,q@a@u)
                    if rho==1:
                        add('diagunit',q@unit(a@u))
            assert set(values)==set(actual)
            for k,columns in values.items():
                correct = np.argmax(columns,axis=0)==d.target
                np.testing.assert_array_equal(actual[k][j,h],[correct[:d.nv].sum(),correct[d.nv:].sum()],err_msg=k)
    print('Checked all 15 class rules against dense calculations, including class masks and singleton behavior.')


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
