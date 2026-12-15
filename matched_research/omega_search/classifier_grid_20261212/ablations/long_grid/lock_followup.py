"""Choose from one-factor variants using only validation counts. Equal regime weights."""
import numpy as np,pandas as pd
from common import *
from variants import design,TEN
def long_children(b,kind='child'):
    scores={}
    for file in sorted((ROOT/'results'/b).glob(kind+'*.npz')):
        with np.load(file) as x:
            info=json.loads(str(x['info']))
            for name in x.files:
                if name=='info':continue
                assert name not in scores
                scores[name]=x[name]
    return scores,info
def lock():
    rows=[]
    for b in BANKS:
        s,info=long_children(b)
        assert set(s)==set(design())
        for key,counts in s.items():
            x=counts[...,0].astype(float)*100/info['validation']
            a=np.stack((x[:10].mean(0),x[10],x[11]))
            low=a[:,:,:14]
            high=a[:,:,20:]
            rows.append(dict(bank=b,name=key,low_clean=low[:,0].mean(),low_sym=low[:,1:5].mean(),
                             high_clean=high[:,0].mean(),high_sym=high[:,1:5].mean()))
    f=pd.DataFrame(rows).groupby('name').mean(numeric_only=True)
    f['both']=f.mean(axis=1)
    f['low']=(f.low_clean+f.low_sym)/2
    f['high']=(f.high_clean+f.high_sym)/2
    f=f.sort_values('both',ascending=False)
    winners={c:f[c].idxmax() for c in f.columns}
    perparent={}
    for p in TEN:
        q=f.loc[[k for k,d in design().items() if p in d['parents']]]
        perparent[p]=q.both.idxmax()
    doc=dict(common=winners,parent=perparent)
    dst=ROOT/'winners.json'
    if dst.exists():assert read(dst)==doc
    else:dst.write_text(json.dumps(doc,indent=2)+'\n')
    f.to_csv(ROOT/'followup_validation.csv',float_format='%.6f')
    print(doc)
if __name__=='__main__':lock()
