from pathlib import Path
import numpy as np
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
UI=HERE.parents[3]/'vast_herding_dashboard_20261120'
BANKS=('byol','simclr','imagenet50')
REF='k13_a0.25'
GLOB='k0_a0.25'
def load(bank,partial=False):
    scores={}
    runs=[]
    path=HERE/'results'/bank
    for f in sorted(path.glob('*.npz')):
        if f.stem in ('repeat1','repeat2') or f.name.startswith('pool') or '.tmp.' in f.name:continue
        with np.load(f) as x:
            info=json.loads(str(x['info']))
            counts={k:x[k] for k in x.files if k!='info'}
            assert not scores.keys() & counts.keys()
            scores.update(counts)
            runs.append((f.stem,info))
    if not partial:
        pooled=[]
        for i in range(12):
            with np.load(path/f'pool{i}.npz') as x:
                pooled.append({k:x[k] for k in x.files if k!='info'})
                runs.append((f'pool{i}',json.loads(str(x['info']))))
        scores.update({k:np.stack([q[k] for q in pooled]) for k in pooled[0]})
    denom=np.array([info['validation'],info['test']])
    labels=pd.read_csv(HERE/f'{bank}_pairs.csv')
    assert labels.selection.nunique()==12
    for k,v in scores.items():
        assert v.shape==(12,len(labels)//240,20,2) and (v>=0).all() and (v<=denom).all(),k
    return labels,scores,denom,runs

def balanced(v):
    return np.stack([v[:10].mean(0),v[10],v[11]])

def preview(b,partial=True):
    labels,raw,den,r=load(b,partial)
    orig=pd.read_csv(UI/'paper_classifiers.csv')
    orig=orig[orig.bank.eq(b)]
    for k,head in [(REF,'local'),(GLOB,'global'),('k0_a0','cosine')]:
        joined=labels.assign(new=raw[k][...,1].ravel()*100./den[1]).merge(orig,on=['membership_key','budget','condition','method','annotation_sha256'],validate='1:1')
        assert len(joined)==len(labels)//6
        diff=(joined.new-joined[head]).abs()
        print(b,k,len(joined),diff.max().round(4),diff.gt(1e-5).sum())
    for regime,s in [('clean',slice(1)),('symmetric',slice(1,5)),('human',slice(5,6))]:
        if regime=='human' and b=='imagenet50':continue
        m={k:balanced(v)[:,s,:14,1].mean()*100/den[1] for k,v in raw.items()}
        print(b,regime,'local',round(m[REF],3),'global',round(m[GLOB],3),'best',[ (k,round(v,3)) for k,v in sorted(m.items(),key=lambda x:-x[1])[:5]])
        print('vs local',[(k,round(m[k]-m[REF],3)) for k in ('k100_a0.25','k200_a0.3','k13_a0.5','k0_a0.1','k0_a0.15','pairs','k0_a0')])
if __name__=='__main__':
    for b in BANKS:preview(b)
