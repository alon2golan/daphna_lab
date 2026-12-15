"""Choose parameters using only CIFAR-100 BYOL validation counts."""
from pathlib import Path
import numpy as np
import json
HERE=Path(__file__).resolve().parent

def lock():
    val={}
    for path in sorted((HERE/'results/byol').glob('sweep*.npz')):
        with np.load(path) as r:
            assert json.loads(str(r['info']))['validation']==5000
            val.update({key:r[key][...,:14,0]/50 for key in r.files if key!='info'})
    assert len(val)==181
    result={}
    for name,s in [('clean',slice(0,1)),('symmetric',slice(1,5))]:
        scores={k:float(np.mean([v[:10,s].mean(),v[10,s].mean(),v[11,s].mean()])) for k,v in val.items()}
        result[name]={}
        for fam in ('all','global','local'):
            ranked=sorted(((-v,k) for k,v in scores.items() if fam=='all' or k.startswith('k0_')==(fam=='global')))
            result[name][fam]=dict(key=ranked[0][1],validation=-ranked[0][0])
            print(name,fam,[(k,round(-v,4)) for v,k in ranked[:4]])
    path=HERE/'lock.json'
    if path.exists():
        assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':lock()
