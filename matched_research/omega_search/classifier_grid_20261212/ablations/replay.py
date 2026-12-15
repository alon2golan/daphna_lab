"""Independent NumPy check at selected prefixes including all three feature banks."""
from data import *
import sys
sys.path.insert(0,str(HERE.parent))
from core import frozen,validated

for bank in BANKS:
    train,_,_,elig,ann,test,truth=validated(bank)
    meta=json.loads((HERE/f'{bank}.json').read_text())
    inputs=np.load(HERE/f'{bank}.npz')
    ops=frozen()
    u=ops['unit']
    z,q=u(train),u(test)
    mu=z.mean(0,dtype=np.float64)
    r=ops['local_residuals'](z,inputs['near']).astype(np.float64)
    r-=r.mean(0)
    cov=r.T@r/len(r)
    e,v=np.linalg.eigh(cov)
    cells,raw,den,_=load(bank)
    for l,a in [(.5,.75),(.75,1.)]:
        key=f'reg{l:g}_a{a:g}'
        w=(v*((1-l)*e+l*e.mean())**(-a))@v.T
        y=u((q-mu)@w)
        for acq,case,b in [(0,0,100),(8,3,400),(10,4,1400),(11,1,2000),(9,len(meta['cases'])-1,1000)]:
            ids=inputs['orders'][acq,:b]
            obs=ann[meta['cases'][case]][ids]
            x=u((z[ids]-mu)@w)
            classes=np.unique(obs)
            means=u(np.array([x[obs==c].mean(0) for c in classes]))
            p=classes[(y@means.T).argmax(1)]
            delta=int((p==truth).sum())-int(raw[key][acq,case,b//100-1,1])
            assert abs(delta)<=1,(bank,key,acq,case,b,delta)
            print(bank,key,acq,case,b,delta,flush=True)
