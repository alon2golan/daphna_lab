from engine import *
from alternatives import base

def grid(t,i):
    ev=base(t)
    eg=eig(covariance(t.z.double()))
    for name,(e,v) in [('reg',ev),('greg',eg)]:
        configs=[(.5,.75),(.5,1.),(.75,1.),(.3,.75),(.5,.25)]
        if name=='greg' and i==0:configs=[(l,a) for l in [.0001,.001,.01,.03,.1,.2,.3,.5,.75,.9] for a in [.25,.5,.75,1.]]
        if not i and name=='reg':continue
        for l,a in configs:
            start=sync()
            t.proto(f'{name}{l:g}_a{a:g}',*t.mapped(((1-l)*e+l*e.mean(),v),a),start=start)
    if i:
        for k,alphas in [(13,[.25,.5,.75,1]),(0,[.25,0,.15,.1,.5]),(1,[.5]),(100,[.25,.4,.5]),(200,[.3])]:
            E=eg if k==0 else ev if k==13 else eig(covariance(residual(t.z,neighbors(t.z,k)).double()))
            for a in alphas:
                t.proto(f'k{k}_a{a:g}',*t.mapped(E,a))
