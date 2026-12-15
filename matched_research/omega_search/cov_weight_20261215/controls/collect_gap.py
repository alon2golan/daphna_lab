"""Join the new controls only if both original U-Herding selectors finished."""
import json
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
METHODS=['released_uherding','uherding']
KEY=['bank','condition','draw','budget']

def read():
    tasks=json.loads((HERE/'gap_tasks.json').read_text())
    assert len(tasks)==38 and tasks[:2]==json.loads((HERE/'tasks.json').read_text())[:2]
    pieces=[]
    for i,task in enumerate(tasks):
        folder=HERE/('scores' if i<2 else 'gap_scores')
        for m in METHODS:
            path=folder/f'{i:02d}_{m}.csv'
            if not path.exists():continue
            t=pd.read_csv(path,dtype={'draw':str})
            for k,v in {**task,'seed':0,'method':m}.items():
                if not t[k].eq(v).all():raise ValueError(f'{path} differs in {k}')
            assert list(t.budget)==list(range(100,1401,100))
            assert t.one_nn.between(0,100).all() and t.membership_key.str.fullmatch('[0-9a-f]{64}').all()
            t['draw']=t.draw.replace('fixed','0').astype(int)
            pieces.append(t)
    return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()

def join(t):
    if t.empty:return t
    if t.duplicated(KEY+['method']).any():raise ValueError('Duplicate controls')
    sources=pd.concat([pd.read_csv(STUDY/f'gap_draws_{b}.csv') for b in ('byol','simclr','imagenet50')])
    anchors=sources[sources.method.eq('disagreement')][KEY+['annotation_sha256','seed']]
    paired=t.merge(anchors,on=KEY+['annotation_sha256','seed'],validate='many_to_one')
    if len(paired)!=len(t):raise ValueError('Unmatched draw or seed')
    wide=t.pivot(index=KEY,columns='method',values='one_nn').reindex(columns=METHODS).dropna().reset_index()
    all_rows=pd.read_csv(STUDY/'gap_repeat.csv')
    frame=all_rows.merge(wide,on=KEY,validate='one_to_one')
    out=[]
    for (b,c),part in frame.groupby(['bank','condition']):
        if len(part)!=(14 if c=='cifar100n' else 42):continue
        ref=part[['strongest',*METHODS]].max(axis=1,skipna=False)
        for m in ('disagreement','smooth','mh_disagreement','relative_votes'):
            d=(part[m]-ref).groupby(part.budget).mean().round(6)
            assert len(d)==14
            out.append(dict(bank=b,condition=c,method=m,wins=d.gt(0).sum(),mean_pp=d.mean()))
    return pd.DataFrame(out)

if __name__=='__main__':
    data=read()
    result=join(data)
    print(len(data)//14,'of 76 individual controls ready, including the original human check')
    if not result.empty:
        for table,name in [(data,'gap_u_scores'),(result,'gap_u_panel')]:
            temp=STUDY/(name+'.pending')
            table.to_csv(temp,index=False,float_format='%.7f')
            temp.replace(STUDY/(name+'.csv'))
