"""Merge verified counts without replacing any published scores. Only complete pairs are ranked."""
from common import *
from variants import TEN, design
from lock_followup import long_children
import pandas as pd
UI=ROOT.parents[4]/'vast_herding_dashboard_20261120'
ARCHIVE=UI/'neighbour_ablations.npz'
OLD20=list(range(100,2001,100))
ALL=OLD20+ENDPOINTS
L='k13_a0.25'
S='reg0.75_a1.25'
G='k0_a0.25'

def files(group):
    for f in group:
        if '.pending.' in f.name:continue
        with np.load(f,allow_pickle=False) as z:
            yield {k:z[k] for k in z.files if k!='info'}
def fused(b,d,group='scores_mix'):
    folder=ROOT/group/b
    paths=[folder/f'd{d}_{i}.npz' for i in range(12)]
    if not all(f.exists() for f in paths):return {}
    items=list(files(paths))
    return {k:np.stack([x[k] for x in items]) for k in items[0]}

def lock_fusion(den):
    candidates=[]
    for b in BANKS:
        f=fused(b,0)
        if not f:return ''
        for name,v in f.items():
            if not name.startswith('fusion'):continue
            val=v[...,0].astype(float)*100/den[b+'_den'][0]
            x=np.stack([val[:10].mean(0),val[10],val[11]])
            score=np.mean([x[:,r,h].mean() for h in [slice(14),slice(20,None)] for r in [slice(1),slice(1,5)]])
            candidates.append((name,b,score))
    tab=pd.DataFrame(candidates,columns=['name','bank','score']).pivot(index='name',columns='bank',values='score')
    tab['mean']=tab.mean(axis=1)
    tab=tab.sort_values('mean',ascending=False)
    tab.to_csv(ROOT/'blend_validation.csv',float_format='%.6f')
    winning=tab.index[0]
    if (ROOT/'blend_lock.json').exists():assert read(ROOT/'blend_lock.json')['name']==winning
    else:(ROOT/'blend_lock.json').write_text(json.dumps({'name':winning})+'\n')
    return winning

def bank_scores(archive,b,draw,audit):
    folder=ROOT/'results'/b
    old=dict(zip(archive['repeats' if draw else 'keys'].tolist(),archive[b+str(draw)]))
    den=archive[b+'_den']
    new={}
    extra={}
    def check(k,x,y,source):
        diff=np.abs(x.astype('int32')-y)
        audit.append(dict(bank=b,draw=draw,name=k,source=source,n=x.size,different=int((diff>0).sum()),max_diff=int(diff.max())))
        assert diff.max()<=2,(b,k,source,diff.max())
    if not draw:
        for f in files([*folder.glob('alt*.npz'),*folder.glob('sweep*.npz'),*folder.glob('repeat0.npz')]):
            assert not set(new).intersection(f)
            new.update(f)
        if all((folder/f'pool{i}.npz').is_file() for i in range(12)):
            cells=list(files([folder/f'pool{i}.npz' for i in range(12)]))
            new.update({k:np.stack([c[k] for c in cells]) for k in cells[0]})
        extra,meta=long_children(b)
        assert set(extra)==set(design())
    else:
        for f in files(folder.glob(f'repeat{draw}.npz')):new.update(f)
        for f in files(folder.glob(f'extra{draw}.npz')):extra.update(f)
    assert set(new)<=set(old)
    out={k:np.concatenate([old[k],v],axis=2) for k,v in new.items()}
    if draw:extra.update(fused(b,draw,"scores_global"))
    for k,v in extra.items():
        if k in old:
            check(k,v[:,:,:20],old[k],'old')
            v=np.concatenate([old[k],v[:,:,20:]],axis=2)
        if k in out:check(k,v,out[k],'long')
        else:out[k]=v
    for k,v in fused(b,draw).items():
        if k in out:check(k,v,out[k],'score blend')
        elif k in old:
            check(k,v[:,:,:20],old[k],'score blend prefix')
            out[k]=np.concatenate([old[k],v[:,:,20:]],axis=2)
        else:out[k]=v
    for k,v in out.items():
        assert v.shape==(12,5 if b=='imagenet50' else 6,36,2) and (v>=0).all() and (v<=den).all(),k
    return out
def pack():
    original=dict(np.load(ARCHIVE))
    winner=lock_fusion(original)
    output={'ten':np.array(TEN),'all_children':np.array(sorted(design())),'winner':np.array(winner)}
    audit=[]
    for b in BANKS:output[b+'_den']=original[b+'_den']
    for draws in ([0],[1,2]):
        series={(b,d):bank_scores(original,b,d,audit) for d in draws for b in BANKS}
        available=sorted(set.intersection(*(set(q) for q in series.values())))
        if not available or L not in available or G not in available:
            assert draws!=[0]
            continue
        output['repeats' if draws[0] else 'keys']=np.array(available)
        for (b,d),detail in series.items():
            output[b+str(d)]=np.stack([detail[k] for k in available])
        print('draws',draws,'settings',len(available),'originals',len(set(available)&set(original['repeats' if draws[0] else 'keys'])),winner)
    report=pd.DataFrame(audit)
    report.to_csv(ROOT/'audit.csv',index=False)
    save(UI/'neighbour_extended.npz',**output)
    meta=dict(ten=TEN,design=design(),winners=read(ROOT/'winners.json'),blend=winner)
    (UI/'neighbour_design.json').write_text(json.dumps(meta,indent=1)+'\n')
    return output

def panels():
    def read_frames(base):
        frames=[pd.read_csv(p) for p in sorted((ROOT/base).glob('*/*.csv'))]
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    df=read_frames('panels')
    if df.empty:return
    mlp=read_frames('mlp')
    idx=['bank','method','condition','budget']
    assert not df.duplicated(idx).any()
    if not mlp.empty:
        assert not mlp.duplicated(idx).any()
        pairs=idx+['membership_key','annotation_sha256','fitted_count','test_count']
        merged=df.merge(mlp[pairs+['mlp']],how='left',on=pairs,validate='1:1')
        assert merged.mlp.count()==len(df.merge(mlp,on=idx))
        df=merged
    else:df['mlp']=np.nan
    for bank,f in df.groupby('bank'):
        info=read(ROOT.parent/(bank+'.json'))
        for r in f.itertuples():
            assert info['annotations'][r.condition][1]==r.annotation_sha256
            assert r.budget in ENDPOINTS and 0<r.fitted_count<=r.budget and r.test_count==info['test_count']
            if r.method!='npc':assert r.fitted_count==r.budget
            if r.method=='probcover':assert r.radius==info['radius']
    df=df.sort_values(idx)
    print('panels',len(df),'MLP',df.mlp.count())
    df.to_csv(UI/'classifier_long.csv',index=False,float_format='%.6f')
if __name__=='__main__':
    pack()
    panels()
