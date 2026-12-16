"""Recompute complete cosine 1NN histories, with a paired control integrity check."""
import sys
import numpy as np
import pandas as pd
from evidence import HERE,inputs,pilot,cases,sha,STEPS,BANKS,FIXED,RULES
from evidence_follow import OTHERS
from evidence_cpu import NEW
from noise_report import KEY
from class_report import comparisons,stats,wide

SETS={'pilot':BANKS,'blend':BANKS,'extend':OTHERS,'extra':list(FIXED),'hold':OTHERS,'noisy':list(FIXED)}

def score(b,phase):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    rows=[]
    archive=np.load(HERE/f'evidence_{phase}_{b}.npz')
    parent='extra' if phase in ('extra','noisy') else 'pilot'
    history=np.load(HERE/f'cv_{parent}_{b}.npz')
    pins=pd.read_csv(HERE/f'evidence_{phase}_lock.csv')
    ref=pd.read_csv(HERE/'cv_trials.csv')
    ref=ref[ref.bank.eq(b)&ref.method.eq('scalar')].set_index(['condition','budget'])
    for r in pins[pins.bank.eq(b)].itertuples():
        v=y[r.condition]
        a=archive[r.condition+'_'+r.method]
        baseline=history[r.condition+'_scalar']
        assert sha(a)==r.order_digest and ann[r.condition][1]==r.annotation_sha256 and r.seed==0
        assert len(a)==len(np.unique(a))==2000 and a.min()>=0 and a.max()<len(x)
        np.testing.assert_array_equal(a[:100],baseline[:100])
        sim=test@x[a].T
        for n in STEPS:
            idx=a[:n]
            membership=pilot.membership(eligible[idx],v[idx])
            owner=idx[sim[:,:n].argmax(axis=1)]
            val=100*np.mean(v[owner]==truth)
            old=ref.loc[r.condition,n]
            assert old.annotation_sha256==r.annotation_sha256
            if n==100:assert old.membership_key==membership and abs(old.one_nn-val)<1e-6
            rows.append(dict(bank=b,condition=r.condition,method=r.method,budget=n,seed=0,
                        one_nn=val,annotation_sha256=r.annotation_sha256,membership_key=membership,
                        changed=len(np.setdiff1d(idx,baseline[:n]))))
    print(b,len(rows),'verified',flush=True)
    return rows

def calculate(phase):
    output=pd.DataFrame([r for b in SETS[phase] for r in score(b,phase)])
    assert len(output)=={'pilot':400,'blend':300,'extra':800,'extend':80,'hold':80,'noisy':800}[phase]
    output.to_csv(HERE/f'evidence_{phase}_trials.csv',index=False,float_format='%.7f')

def paired(phases):
    z=pd.concat([wide('evidence_'+s+'_trials.csv') for s in phases if s not in ('blend','hold','noisy')],ignore_index=True)
    if 'blend' in phases:
        other=pd.concat([wide('evidence_'+s+'_trials.csv') for s in phases if s in ('blend','hold','noisy')],ignore_index=True)
        z=z.merge(other,on=KEY,how='left',validate='one_to_one')
    q=comparisons()
    q=q.merge(z,on=KEY,validate='one_to_one')
    assert len(q)==len(z) and q[NEW].notna().all()
    return q

def display(q):
    a=q[q.budget.le(1400)].copy()
    for ref in ['originals','scalar']:
        g=a[a.condition.eq('clean')]
        print('vs',ref)
        print(g[RULES].sub(g[ref],axis=0).groupby(g.bank).mean().round(3).to_string())
    d=(a[NEW]-a.originals).round(6)
    print(d.groupby(a.condition.str.replace(r'\d+$','',regex=True)).agg(['mean',lambda a:a.gt(0).sum(),'size']).round(3))

def report():
    q=paired(list(SETS))
    assert len(q)==980
    assert q.times.notna().all()
    rows=stats(q,'1NN',RULES+['times','boost','added'],['maxherding','uherding','published','fine_pc','originals','with_npc','matched',
                           'ci_ref','extended','budget_oracle','scalar','unit','now3','lead','leading','feature'],[1400,2000])
    m=wide('cv_mlp.csv','cpu_mlp')
    m=m.merge(wide('evidence_mlp.csv','cpu_mlp')[KEY+['feature']],on=KEY,how='left',validate='one_to_one')
    blends=pd.concat([wide('evidence_'+phase+'_mlp.csv','cpu_mlp') for phase in ('blend','hold')],ignore_index=True)
    m=m.merge(blends[KEY+['times']],on=KEY,validate='one_to_one')
    assert len(m)==126 and m['feature'].notna().sum()==70 and m.times.notna().all()
    m['originals']=m[['maxherding','uherding','fine_pc','pc']].max(axis=1)
    m['matched']=m[['originals','mix_ball']].max(axis=1)
    rows.extend(stats(m,'MLP',[NEW,'times'],['maxherding','uherding','fine_pc','originals','matched','scalar','mix_unit','now3','leading','feature'],[1400]))
    pair=pd.concat([pd.read_csv(HERE/f'evidence_noise_{src}.csv') for src in ['mlp','product']])
    noise=pair.query('condition!="cifar100n"').pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    noise['originals']=noise[['fine_pc','maxherding','uherding']].max(axis=1,skipna=False)
    for (b,c),g in noise.groupby(KEY[:2]):
        assert sorted(g.budget)==[400,800,1400] and not g.isna().any().any()
        for arm in ['feature','times']:
            for ref in ['maxherding','uherding','fine_pc','originals','scalar']:
                d=(g[arm]-g[ref]).round(6)
                rows.append(dict(bank=b,condition=c,method=arm,reference=ref,metric='MLP screen',limit=1400,
                                 wins=d.gt(0).sum(),ties=d.eq(0).sum(),n=len(d),mean_pp=d.mean()))
    t=pd.DataFrame(rows)
    t.to_csv(HERE/'evidence_summary.csv',index=False,float_format='%.7f')
    display(q)

if __name__=='__main__':
    for item in sys.argv[1:]:
        if item=='report':report()
        elif item=='inspect':display(paired(['pilot']))
        else:calculate(item)
