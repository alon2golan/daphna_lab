"""Recheck parents and validation-selected refinements on the two held-back draws."""
from longer import *
from variants import TEN
idx=int(sys.argv[1])
d=1+idx//3
t=Expanded(BANKS[idx%3],'extra'+str(d),d,True)
fixed=read(ROOT/'winners.json')
new=set(TEN+list(fixed['common'].values())+list(fixed['parent'].values()))
for k in [5,13,50,100]:
    e,v=base(t) if k==13 else eig(covariance(residual(t.z,neighbors(t.z,k)).double()))
    if k==13:
        t.proto('k13_a0.25',*t.mapped((e,v)))
        t.proto('k0_a0.25',*t.mapped(eig(covariance(t.z.double()))))
    for key,meta in design().items():
        if meta['k']==k and key in new:
            l=meta['l']
            t.proto(key,*t.mapped(((1-l)*e+l*e.mean(),v),meta['a'],normalize=meta['unit']))
assert set(t.scores)==new|{'k13_a0.25','k0_a0.25'}
t.save()
