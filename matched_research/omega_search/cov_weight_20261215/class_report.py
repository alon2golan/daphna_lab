"""Standalone per-bank reference comparisons for the new weights."""
import sys
import pandas as pd
import numpy as np
from noise_report import controls,KEY,HERE

def wide(path,column='one_nn'):
    t=pd.read_csv(HERE/path)
    assert not t.duplicated(KEY+['method']).any() and t.seed.eq(0).all()
    assert t[column].between(0,100).all() and t.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    return t.pivot(index=KEY,columns='method',values=column).reset_index()

def join(t,other):
    return t.merge(other,on=KEY,validate='one_to_one',how='left')

def comparisons():
    q=controls()[KEY+['best3','published','npc','combined','maxherding','uherding','fine_pc']].copy()
    q['originals']=q[['best3','published']].max(axis=1)
    q['with_npc']=q[['originals','npc']].max(axis=1)
    paper=wide('direction_papers.csv')
    q=join(q,paper)
    q['extended']=q[['originals','with_npc','combined','pc_calibrated','typiclust']].max(axis=1)
    pc=pd.read_csv(HERE/'immediate_pc.csv')
    q=join(q,pc[KEY+['any7']])
    q['budget_oracle']=q[['originals','any7']].max(axis=1)
    baseline=pd.read_csv(HERE/'immediate_raw.csv').query('geometry=="now3"')
    now=baseline.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    q=join(q,now[KEY+['binary','scalar']].rename(columns={'binary':'parent','scalar':'now3'}))
    q['ci_ref']=q[['best3','parent']].max(axis=1)
    q['matched']=q[['originals','parent']].max(axis=1)
    q=join(q,wide('cv_trials.csv'))
    q=join(q,wide('match_trials.csv')[KEY+['match','mismatch','smoothed']])
    q=join(q,wide('pending_trials.csv')[KEY+['pending']])
    q=join(q,pd.read_csv(HERE/'pending_extension.csv')[KEY+['one_nn']].rename(columns={'one_nn':'guard'}))
    q=join(q,pd.read_csv(HERE/'pending_stop.csv')[KEY+['one_nn']].rename(columns={'one_nn':'stop'}))
    assert len(q)==980 and q[['now3','guard','originals','matched']].notna().all().all()
    return q

def stats(q,metric,methods,refs,limits):
    rows=[]
    for limit in limits:
        for (b,c),g in q[q.budget.le(limit)].groupby(KEY[:2]):
            assert len(g)==limit//100
            for m in methods:
                if g[m].isna().all():continue
                assert g[m].notna().all()
                for r in refs:
                    if m==r or g[r].isna().any():continue
                    diff=(g[m]-g[r]).round(6)
                    rows.append(dict(bank=b,condition=c,method=m,reference=r,metric=metric,limit=limit,
                        wins=diff.gt(0).sum(),ties=diff.eq(0).sum(),n=len(diff),mean_pp=diff.mean()))
    return rows

def summarize(neural):
    q=comparisons()
    rules=['unit','scalar','now3','leading','lead','tail','blend','cap','match','smoothed','mismatch','pending','guard','stop']
    all_rows=stats(q,'1NN',rules,['maxherding','uherding','published','fine_pc','originals','with_npc','matched',
                                 'ci_ref','extended','budget_oracle','scalar','unit','now3','stop'],[1400,2000])
    g=pd.read_csv(HERE/'pending_trials.csv').query('budget<=1400').pivot(index=KEY,columns='method',values='validation').reset_index()
    v=join(g,pd.read_csv(HERE/'immediate_val.csv')[KEY+['best3','now3_binary']])
    v['ci_ref']=v[['best3','now3_binary']].max(axis=1)
    all_rows.extend(stats(v,'validation', ['pending','guard','now3'],['best3','ci_ref','now3'],[1400]))
    if neural:
        mlp=join(wide('cv_mlp.csv','cpu_mlp'),wide('pending_mlp.csv','cpu_mlp'))
        mlp=join(mlp,wide('pending_stop_net.csv','cpu_mlp'))
        mlp['originals']=mlp[['maxherding','uherding','fine_pc','pc']].max(axis=1)
        mlp['matched']=mlp[['originals','mix_ball']].max(axis=1)
        all_rows.extend(stats(mlp,'MLP',['leading','lead','scalar','now3','guard','stop'],
                              ['maxherding','uherding','fine_pc','originals','matched','scalar','mix_unit','now3'],[1400]))
    out=pd.DataFrame(all_rows)
    if neural:out.to_csv(HERE/'class_comparison.csv',index=False,float_format='%.7f')
    t=out.query('method=="guard" and condition=="clean" and limit==1400')
    for metric in t.metric.unique():
        a=t[t.metric.eq(metric)].copy()
        a['display']=[f'{i.wins} {i.mean_pp:+.2f}' for i in a.itertuples()]
        print(metric,a.pivot(index='bank',columns='reference',values='display').to_string(),sep='\n')
if __name__=='__main__':summarize('pilot' not in sys.argv)
