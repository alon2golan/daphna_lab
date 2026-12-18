"""Choose on validation, before test jobs are allowed to run."""
import json
import os
import numpy as np
from design import HOME, ALL, ORIGINAL, PIN, BANKS, CASES, expected


def read_scores(folder,bank):
    result={}
    with np.load(HOME/'counts'/folder/(bank+'.npz'),allow_pickle=False) as z:
        assert str(z['pin'])==PIN and z['bank'].item()==bank and z['split'].item()==folder
        den=int(z['den'])
        assert den==((6427 if bank=='imagenet50' else 5000) if folder=='validation' else
                     (2500 if bank=='imagenet50' else 10000))
        assert set(z.files)==set(ALL)|set(ORIGINAL)|{'pin','bank','split','den','order_sha'}
        for k in list(ALL)+list(ORIGINAL):
            a=z[k]
            n=5 if bank=='imagenet50' else 6
            if k in ALL and ALL[k]['family']=='D':n-=4
            assert a.shape==(12,n,20) and a.min()>=0 and a.max()<=den
            result[k]=100.*np.stack([a[:10].mean(0),a[10],a[11]])/den
    return result


def choose():
    data=[read_scores('validation',b) for b in BANKS]
    scores={}
    for k in ALL:
        clean=float(np.mean([z[k][:,0].mean() for z in data]))
        scores[k]=dict(clean=clean)
        if ALL[k]['family']!='D':
            sym=float(np.mean([z[k][:,1:5].mean() for z in data]))
            scores[k].update(symmetric=sym,joint=(clean+sym)/2)
    groups={f:expected(f) for f in 'ABCD'}
    groups.update(all=set(ALL))
    choices={}
    for f,ks in groups.items():
        choices[f]={}
        for regime in ('joint','clean','symmetric'):
            eligible=sorted(k for k in ks if regime in scores[k])
            if eligible:choices[f][regime]=max(eligible,key=lambda k:scores[k][regime])
    return dict(pin=PIN,choices=choices,validation=scores)


def freeze():
    obj=choose()
    path=HOME/'locked.json'
    if path.exists():
        assert obj==json.loads(path.read_text())
    else:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
        os.link(tmp,path)
        tmp.unlink()
    print(obj['choices'])


if __name__=='__main__':freeze()
