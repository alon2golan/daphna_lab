"""Decompose each overlap count into a variance and a squared mean."""
import sys
import hashlib
import numpy as np
import pandas as pd

from angular import HERE,pilot,inputs,BANKS,EXTRA,sha,make_kernel,immediate,orders,cases,validation
from class_report import comparisons,stats,KEY
from transfer_cpu_report import PAIR

RULES=['variance','squared']
ALL=BANKS+EXTRA


def part(name):
    if name not in RULES:raise ValueError(name)
    def overlap(a,b=None):
        p=np.clip(a,0.,1.)**2
        return p*(1-p) if name=='variance' else p*p
    return overlap


def generate(b):
    x,_,_,_,y,frozen,_,near,z,_=inputs(b)
    assert b in ALL and (b=='imagenet50' or 'cifar100n' in y)
    k=make_kernel(b,x,frozen,near,z)
    base=orders(b)['positive']
    paths={}
    for m in RULES:
        a=immediate(k,z,similarity=part(m))
        assert a[0]==base[0] and len(a)==len(np.unique(a))==2000
        paths[m]=a
        print(b,m,len(np.setdiff1d(a[:1400],base[:1400])),flush=True)
    np.savez_compressed(HERE/f'overlap_parts_{b}.npz',**paths)


def lock():
    t=pd.DataFrame([dict(bank=b,method=m,order_digest=sha(np.load(HERE/f'overlap_parts_{b}.npz')[m]))
                    for b in ALL for m in RULES])
    blob=t.to_csv(index=False).encode()
    p=HERE/'overlap_parts_lock.csv'
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def history(b,m):
    t=pd.read_csv(HERE/'overlap_parts_lock.csv')
    a=np.load(HERE/f'overlap_parts_{b}.npz')[m]
    assert t[t.bank.eq(b)&t.method.eq(m)].order_digest.item()==sha(a)
    return a


def score(b,valid):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    if valid:test,truth=validation(b,e)
    base=orders(b)['positive']
    rows=[]
    for m in [*RULES,'positive']:
        ids=history(b,m) if m in RULES else base
        sim=test@x[ids].T
        for n in range(100,2001 if not valid else 1401,100):
            a=ids[:n]
            near=a[sim[:,:n].argmax(1)]
            changes=len(np.setdiff1d(a,base[:n]))
            for c in cases(b) if valid else y:
                v=y[c]
                rows.append(dict(bank=b,condition=c,budget=n,seed=0,method=m,changed=changes,annotation_sha256=ann[c][1],
                                membership_key=pilot.membership(e[a],v[a]),one_nn=100*np.mean(v[near]==truth)))
    return rows


def run(valid):
    t=pd.DataFrame([r for b in ALL for r in score(b,valid)])
    u=t.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    assert len(t)==(378 if valid else 2940)
    assert t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    if valid:
        t.to_csv(HERE/'overlap_parts_validation.csv',index=False,float_format='%.7f')
        g=u[u.condition.eq('clean')].groupby('bank')[RULES+['positive']].mean()
        print(g.sub(g.positive,axis=0).round(3))
        return
    other=pd.read_csv(HERE/'overlap_parts_validation.csv')
    assert len(t.merge(other,on=PAIR,validate='one_to_one'))==len(other)
    old=pd.concat([pd.read_csv(HERE/f'{stem}_trials.csv') for stem in ['angular','angular_extra']])
    audit=t.merge(old,on=PAIR,validate='one_to_one')
    assert len(audit)==980
    np.testing.assert_allclose(audit.one_nn_x,audit.one_nn_y,atol=1e-6)
    poisson=pd.concat([pd.read_csv(HERE/f'{stem}_trials.csv') for stem in ['cover_chance','chance_transfer']])
    poisson=poisson[poisson.kernel.eq('shared')&poisson.method.eq('poisson')]
    unit=pd.read_csv(HERE/'immediate_raw.csv').query("geometry=='now3' and method=='directed'")
    for m,k in [('poisson',poisson),('unit',unit)]:
        u=u.merge(k[KEY+['one_nn']].rename(columns={'one_nn':m}),on=KEY,validate='one_to_one')
    assert len(u)==980
    cols=['maxherding','uherding','fine_pc','published','originals','with_npc','budget_oracle','extended','now3']
    u=u.merge(comparisons()[KEY+cols],on=KEY,validate='one_to_one')
    s=pd.DataFrame(stats(u,'1NN',RULES,['positive','poisson','unit',*cols],[1400,2000]))
    t.to_csv(HERE/'overlap_parts_trials.csv',index=False,float_format='%.7f')
    s.to_csv(HERE/'overlap_parts_summary.csv',index=False,float_format='%.7f')
    print(s.query('limit==1400 and condition=="clean" and reference in ["positive","unit","originals"]').pivot(
          index=['method','bank'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


def fit(b,i):
    import local_check
    local_check.torch.set_num_threads(1)
    a=history(b,'variance')
    local_check.run(b,cases(b),[f'overlap_var_{i}'],list(range(100,1401,100))[i::2],
                    external=lambda bank,c,m,n,e,v:a[:n])


def report():
    fits=pd.concat([pd.read_csv(p) for b in BANKS for p in (HERE/b/'human_cpu').glob('*_overlap_var_*.csv')])
    fits['method']='variance'
    t=pd.read_csv(HERE/'overlap_parts_trials.csv')
    net=fits.merge(t[PAIR+['one_nn']],on=PAIR,validate='one_to_one')
    assert len(net)==len(fits)==70 and net.cpu_mlp.between(0,100).all()
    net.to_csv(HERE/'overlap_parts_mlp.csv',index=False,float_format='%.7f')
    old=pd.read_csv(HERE/'consensus_readouts.csv')
    poisson=pd.read_csv(HERE/'cover_chance_mlp.csv')
    q=pd.concat([net,old,poisson]).pivot(index=KEY,columns='method',values='cpu_mlp').reset_index()
    from vote_report import add_radius
    q['originals']=q[['maxherding','uherding','fine_pc','published','pc']].max(axis=1)
    q=add_radius(q,'cpu_mlp')
    q['unit']=q.mix_unit
    s=pd.DataFrame(stats(q,'MLP',['variance'],['positive','originals','now3','maxherding','fine_pc','uherding',
                                                'published','unit','poisson'],[1400]))
    s.to_csv(HERE/'overlap_parts_mlp_summary.csv',index=False,float_format='%.7f')
    print(s[s.reference.isin(['originals','positive','unit'])].pivot(index=['condition','bank'],columns='reference',
                                                        values=['wins','mean_pp']).round(3).to_string())


if __name__=='__main__':
    m=sys.argv[1]
    if m=='lock':lock()
    elif m=='valid':run(True)
    elif m=='test':run(False)
    elif m=='mlp':report()
    elif len(sys.argv)==3:fit(m,int(sys.argv[2]))
    else:generate(m)
