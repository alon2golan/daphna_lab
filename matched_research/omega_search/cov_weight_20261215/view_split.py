"""Separate the information predicted by graph coordinates from the residual."""
import sys
import numpy as np

from angular import centered, pilot
from view_average import (ALL, HERE, TwoViews, ViewScreen, cover, inputs, make_kernel, parent,
                          past, lock, report)

ARMS=['instantf','visual_residual','visual_prediction']


def split(z,f):
    q,r=np.linalg.qr(np.asarray(z,dtype=np.float64),mode='reduced')
    assert np.linalg.matrix_rank(r)==r.shape[1]
    # Use blocks to avoid forming an image-by-image projector.
    prediction=np.empty_like(f)
    for start in range(0,f.shape[1],128):
        block=slice(start,start+128)
        y=f[:,block]
        p=q@(q.T@y)
        np.testing.assert_allclose(q.T@(y-p),0.,atol=1.e-9)
        prediction[:,block]=p
    return f-prediction,prediction


def generate(bank):
    x,_,_,_,y,ball,_,near,z,_=inputs(bank)
    assert bank in ALL and (bank=='imagenet50' or 'cifar100n' in y)
    k=make_kernel(bank,x,ball,near,z)
    f=centered(x)
    ref=parent(bank)['instantf']
    orders={}
    for m,v in zip(ARMS,[f,*split(z,f)]):
        if m!='instantf':v=pilot.unit(v)
        np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.,atol=3.e-6)
        ids=cover(k,z,m,count=TwoViews(z,v,'instantf'))
        if m=='instantf':np.testing.assert_array_equal(ids,ref)
        orders[m]=ids
        print(bank,m,len(np.setdiff1d(ids[:1400],ref[:1400])),flush=True)
    dest=HERE/f'view_split_{bank}.npz'
    if dest.exists():
        with np.load(dest) as old:
            for m,ids in orders.items():np.testing.assert_array_equal(ids,old[m])
    else:np.savez_compressed(dest,**orders)


def history(bank,method):
    if method not in ARMS:return past(bank,method)
    return np.load(HERE/f'view_split_{bank}.npz')[method]


screen=ViewScreen('view_split',ARMS,history)


if __name__=='__main__':
    task=sys.argv[1]
    if task in ['lock','valid','test']:
        lock(screen.stem,ARMS)
        if task!='lock':screen.run(task=='valid')
        if task=='test':report(screen)
    elif task=='fit':screen.fit(sys.argv[2],*map(int,sys.argv[3:]))
    elif task=='mlp':screen.report()
    else:generate(task)
