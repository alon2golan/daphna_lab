"""Check symmetric noise endpoints on the same training and head pipelines."""
import hashlib
import json
import sys
import numpy as np
import pandas as pd

import scarce
import class_pair
from scarce import HERE,inputs,make_kernel,pilot,Probe,select,sha,BANKS
from noise_cpu import cases,STEPS,PAIR,FIXED
from noise_report import KEY
from class_report import comparisons
from direction_interval import original

RULES=['calibrated','confidence']
CONTROLS=['maxherding','uherding','published','pc','fine_pc']
RATES=['sym20','sym50']
HUMAN='cifar100n'


def human(m,b):
    return (scarce.history if m=='confidence' else scarce.control)(b,HUMAN,m)[:1400]


def generate(b,c):
    import local_check
    local_check.torch.set_num_threads(1)
    local_check.torch.set_num_interop_threads(1)
    assert b in BANKS and c in RATES
    x,_,_,eligible,y,frozen,_,near,z,ann=inputs(b)
    if b!='imagenet50':
        for m in RULES:
            a=human(m,b)
            p=pd.read_csv(HERE/'scarce_trials.csv')
            v=p[p.bank.eq(b)&p.condition.eq(HUMAN)&p.method.eq(m)&p.budget.eq(1400)].iloc[0]
            assert v.membership_key==pilot.membership(eligible[a],y[HUMAN][a])
            assert v.annotation_sha256==ann[HUMAN][1]
    raw=np.load(pilot.local(pilot.CASE[b][1]),mmap_mode='r')[eligible]
    k=make_kernel(b,x,frozen,near,z)
    d=np.asarray(k.sum(axis=0)).ravel().astype(float)/1e5
    assert np.all(d>0)
    start=scarce.control(b,'clean','calibrated')[:100]
    records=[]
    for m in RULES:
        probe=Probe(b,x,raw,eligible,lambda idx:y[c][idx],z.shape[1])
        def signal(graph,ids,unused):
            u=probe.weights('calibrated',ids)
            mult,a=scarce.adjustment(d,u,m)
            probe.rows[-1].update(exponent=a)
            return mult
        ids=select(k,z,'live_product',signal,limit=1400)
        assert len(ids)==len(np.unique(ids))==1400 and len(probe.rows)==13
        np.testing.assert_array_equal(probe.observed,y[c][ids[:-100]])
        np.testing.assert_array_equal(ids[:100],start)
        np.savez_compressed(HERE/f'noisy_share_{b}_{c}_{m}.npz',ids=ids)
        records.extend(dict(row,bank=b,condition=c,method=m,seed=0,annotation_sha256=ann[c][1],
                            order_digest=sha(ids)) for row in probe.rows)
        if m=='calibrated':ref=ids
        else:print(b,c,m,'changed',len(np.setdiff1d(ids,ref)),flush=True)
    pd.DataFrame(records).to_csv(HERE/f'noisy_share_probe_{b}_{c}.csv',index=False,float_format='%.10f')


def lock():
    p=pd.concat([pd.read_csv(HERE/f'noisy_share_probe_{b}_{c}.csv') for b in BANKS for c in RATES],ignore_index=True)
    assert len(p)==156 and p.seed.eq(0).all()
    for (b,c,m),v in p.groupby(['bank','condition','method']):
        a=np.load(HERE/f'noisy_share_{b}_{c}_{m}.npz')['ids']
        assert v.order_digest.eq(sha(a)).all() and len(np.unique(a))==len(a)==1400
        assert v.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        assert v.budget.tolist()==list(range(100,1400,100))
        np.testing.assert_allclose(v.exponent,1-v.mean_uncertainty if m=='confidence' else 0,atol=1e-9)
    assert p[p.budget.eq(100)].groupby(['bank','condition'])[['membership_key','temperature']].nunique().eq(1).all().all()
    blob=p.to_csv(index=False,float_format='%.10f').encode()
    path=HERE/'noisy_share_lock.csv'
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def order(b,c,m,eligible,v):
    if m in [*RULES,*class_pair.RULES]:
        extra=m in class_pair.RULES
        if c==HUMAN:return class_pair.history(b,c,m)[:1400] if extra else human(m,b)
        stem='noisy_pair' if extra else 'noisy_share'
        key=pd.read_csv(HERE/f'{stem}_lock.csv')
        pins=key[key.bank.eq(b)&key.condition.eq(c)&key.method.eq(m)]
        a=np.load(HERE/f'{stem}_{b}_{c}_{m}.npz')['ids']
        assert len(pins)==13 and pins.order_digest.eq(sha(a)).all()
        for row in pins.itertuples():
            ix=a[:row.budget]
            assert row.membership_key==pilot.membership(eligible[ix],v[ix])
        return a
    if m=='published':
        path=HERE.parent/f'transfer_uncertainty_20261212/released/{b}/evaluation/orders/{c}/paired_margin.npz'
        with np.load(path) as f:
            a=f['local'][:1400]
            np.testing.assert_array_equal(f['rows'][:1400],eligible[a])
            np.testing.assert_array_equal(f['known'][:1400],v[a])
            return a
    if m=='fine_pc':return np.load(HERE/f'scale_{b}.npz')[f'plain_{FIXED[b]}'][:1400]
    if m=='pc' and b!='byol':
        from direction_anchor import RADII
        return np.load(HERE/f'scale_{b}.npz')[f'plain_{RADII[b]}'][:1400]
    assert m in ['pc','maxherding','uherding']
    return original(b,c,'probcover' if m=='pc' else m,eligible)[:1400]


def trials(b,ref_only,extra=False):
    x,test,truth,eligible,y,_,_,_,_,ann=inputs(b)
    rows=[]
    for c in cases(b):
        for m in CONTROLS if ref_only else (['calibrated',*class_pair.RULES] if extra else RULES):
            a=order(b,c,m,eligible,y[c])
            assert len(a)==len(np.unique(a))==1400 and a.min()>=0 and a.max()<len(x)
            sim=test@x[a].T
            if m=='calibrated':parent=a
            for n in range(100,1401,100):
                ids=a[:n]
                pred=y[c][ids[sim[:,:n].argmax(1)]]
                rows.append(dict(bank=b,condition=c,budget=n,method=m,seed=0,annotation_sha256=ann[c][1],
                          membership_key=pilot.membership(eligible[ids],y[c][ids]),one_nn=100*np.mean(pred==truth),
                          changed=np.nan if ref_only else len(np.setdiff1d(ids,parent[:n]))))
    return rows


def refs():
    d=pd.DataFrame([row for b in BANKS for row in trials(b,True)])
    assert len(d)==560 and d.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    # The released acquisition replay first differs from the archived order
    # after 700 labels on ImageNet50 sym50. Audit and preserve both sources.
    paths=HERE.parent/'transfer_uncertainty_20261212/released'
    p=json.loads((paths/'imagenet50/certificates/sym50_paired_margin.json').read_text())
    assert [r['ordered_match_to_archive'] for r in p['rounds']]==[True]*7+[False]*7
    a=np.load(paths/'imagenet50/evaluation/orders/sym50/paired_margin.npz')['local']
    assert hashlib.sha256(a.tobytes()).hexdigest()==p['local_order_sha256']
    arc=pd.concat([pd.read_csv(HERE.parent/'adaptive_coverage/published_uherding/accuracy.csv').assign(bank='byol'),
                   pd.read_csv(HERE.parent/'graph_variance_weight_20261211/released_controls/accuracy.csv')])
    au=d.query("method=='published'").merge(arc[KEY+['seed','annotation_sha256','membership_key','one_nn']],
        on=KEY+['seed','annotation_sha256'],validate='one_to_one',suffixes=('','_archive'))
    different=au.bank.eq('imagenet50')&au.condition.eq('sym50')&au.budget.ge(800)
    assert len(au)==112 and different.sum()==7
    assert au.membership_key.ne(au.membership_key_archive).equals(different)
    np.testing.assert_allclose(au.one_nn[~different],au.one_nn_archive[~different],atol=1e-6)
    table=d.pivot(index=KEY,columns='method',values='one_nn').reset_index()
    g=table.merge(comparisons(),on=KEY,validate='one_to_one',suffixes=('','_old'))
    assert len(g)==112
    for col in ['maxherding','uherding','fine_pc']:
        np.testing.assert_allclose(g[col],g[col+'_old'],atol=1e-6)
    g=g.merge(au[KEY+['one_nn_archive']],on=KEY,validate='one_to_one')
    np.testing.assert_allclose(g.published_old,g.one_nn_archive,atol=1e-6)
    from noise_report import controls
    pc=g.merge(controls()[KEY+['probcover','plain']],on=KEY,validate='one_to_one')
    np.testing.assert_allclose(pc.pc,pc.probcover,atol=1e-6)
    np.testing.assert_allclose(np.where(pc.bank.eq('byol'),pc.fine_pc,pc.pc),pc.plain,atol=1e-6)
    np.testing.assert_allclose(g[['pc','fine_pc','uherding','maxherding','one_nn_archive']].max(axis=1),g.originals,atol=1e-6)
    old=pd.read_csv(HERE/'evidence_noise_mlp.csv')
    u=d.merge(old,on=PAIR,validate='one_to_one')
    assert len(u)==72
    np.testing.assert_allclose(u.one_nn_x,u.one_nn_y,atol=1e-6)
    au.to_csv(HERE/'noisy_share_audit.csv',index=False,float_format='%.7f')
    d.to_csv(HERE/'noisy_share_reference.csv',index=False,float_format='%.7f')
    print('560 controls verified. 105 U-Herding prefixes identical to archive and 7 distinct verified replays.')


def score():
    d=pd.DataFrame([row for b in BANKS for row in trials(b,False)])
    baseline=pd.read_csv(HERE/'noisy_share_reference.csv')
    t=pd.concat([baseline,d],ignore_index=True)
    assert len(t)==784 and t.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    assert d.changed.between(0,d.budget-100).all() and d[d.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()
    old=pd.read_csv(HERE/'scarce_trials.csv')
    match=d.merge(old,on=PAIR,validate='one_to_one')
    assert len(match)==56
    np.testing.assert_allclose(match.one_nn_x,match.one_nn_y,atol=1e-6)
    t.to_csv(HERE/'noisy_share_trials.csv',index=False,float_format='%.7f')
    summary(t,'one_nn')


def fit(b,m):
    import local_check
    local_check.torch.set_num_threads(1)
    assert m in [*RULES,*class_pair.RULES,'published','pc']
    stem='noisy_pair' if m in class_pair.RULES else 'noisy_share'
    source='reference' if m in CONTROLS else 'trials'
    data=pd.read_csv(HERE/f'{stem}_{source}.csv')
    t=data.set_index(['bank','condition','method','budget'])
    # Seed the resumable CPU runner only when everything defining the fit
    # matches, including the ordered images, annotations and seed.
    same=[k for k in PAIR if k!='method']
    old=pd.concat([pd.read_csv(HERE/(x+'.csv')) for x in
                   ['evidence_noise_mlp','consensus_readouts','scarce_mlp','class_pair_mlp','vote_pc65']],ignore_index=True)
    old=old.dropna(subset=['cpu_mlp'])
    prior=old[old.bank.eq(b)&old.condition.isin(cases(b))&old.budget.isin(STEPS)].copy()
    prior['cpu_mlp']=prior.cpu_mlp.round(7)
    assert prior.groupby(same).cpu_mlp.nunique().eq(1).all()
    for c in cases(b):
        file=HERE/b/'human_cpu'/f'{c}_noisy_share_{m}.csv'
        if file.exists():continue
        chosen=data[data.bank.eq(b)&data.method.eq(m)&data.condition.eq(c)&data.budget.isin(STEPS)]
        reuse=chosen.merge(prior.drop_duplicates(same)[same+['cpu_mlp']],on=same,validate='one_to_one')
        if len(reuse):
            file.parent.mkdir(parents=True,exist_ok=True)
            reuse.assign(method='noisy_share_'+m)[PAIR+['cpu_mlp']].to_csv(file,index=False)
            print('Verified previous CPU fits',b,c,m,len(reuse),flush=True)
    cache={}
    def choose(bank,c,name,n,e,v):
        if c not in cache:cache[c]=order(bank,c,m,e,v)
        ids=cache[c][:n]
        assert pilot.membership(e[ids],v[ids])==t.loc[b,c,m,n].membership_key
        return ids
    local_check.run(b,cases(b),['noisy_share_'+m],STEPS,external=choose)


def report():
    t=pd.read_csv(HERE/'noisy_share_trials.csv')
    pieces=[pd.read_csv(HERE/'evidence_noise_mlp.csv').query("method in ['maxherding','uherding','fine_pc']")]
    for m in [*RULES,'published','pc']:
        pieces.extend(pd.read_csv(HERE/b/f'human_cpu/{c}_noisy_share_{m}.csv').assign(method=m) for b in BANKS for c in cases(b))
    raw=pd.concat(pieces,ignore_index=True)
    d=t.merge(raw[PAIR+['cpu_mlp']],on=PAIR,validate='one_to_one')
    assert len(d)==len(raw)==168 and d.budget.isin(STEPS).all() and d.cpu_mlp.between(0,100).all()
    h=pd.concat([pd.read_csv(HERE/'scarce_mlp.csv'),pd.read_csv(HERE/'consensus_readouts.csv')])
    match=d.merge(h,on=PAIR,validate='one_to_one')
    assert len(match)>=36
    np.testing.assert_allclose(match.cpu_mlp_x,match.cpu_mlp_y,rtol=0,atol=1e-6)
    d.to_csv(HERE/'noisy_share_mlp.csv',index=False,float_format='%.7f')
    summary(d,'cpu_mlp')


def summary(t,metric,extra=False):
    w=t.pivot(index=KEY,columns='method',values=metric)
    w['originals']=w[CONTROLS].max(axis=1,skipna=False)
    if metric=='one_nn':
        arc=pd.read_csv(HERE/'noisy_share_audit.csv').set_index(KEY)
        w['originals']=np.maximum(w.originals,arc.one_nn_archive.reindex(w.index))
    assert w.notna().all().all()
    rows=[]
    for (b,c),v in w.groupby(['bank','condition']):
        for m in (class_pair.RULES if extra else RULES):
            for k in ['originals',*CONTROLS,'calibrated']:
                if m==k:continue
                g=(v[m]-v[k]).round(6)
                rows.append(dict(bank=b,condition=c,method=m,reference=k,metric=metric,
                                 n=len(g),wins=(g>0).sum(),ties=(g==0).sum(),mean_pp=g.mean()))
    s=pd.DataFrame(rows)
    stem='noisy_pair' if extra else 'noisy_share'
    s.to_csv(HERE/f'{stem}_{metric}_summary.csv',index=False,float_format='%.7f')
    print(s.query("method!='calibrated' and reference in ['originals','calibrated']").pivot(
             index=['bank','condition','method'],columns='reference',values=['wins','mean_pp']).round(3).to_string())


def pair_lock():
    p=pd.concat([pd.read_csv(HERE/f'noisy_pair_probe_{b}_{c}_{m}.csv')
                 for b in BANKS for c in RATES for m in class_pair.RULES],ignore_index=True)
    assert len(p)==156 and p.seed.eq(0).all()
    parent=pd.read_csv(HERE/'noisy_share_lock.csv').query("method=='calibrated' and budget==100")
    first=p[p.budget.eq(100)].merge(parent,on=KEY+['membership_key','annotation_sha256','seed'],validate='many_to_one')
    assert len(first)==12 and first.temperature_x.eq(first.temperature_y).all()
    np.testing.assert_allclose(first.mean_uncertainty_x,first.mean_uncertainty_y,atol=1e-9)
    for (b,c,m),v in p.groupby(['bank','condition','method']):
        a=np.load(HERE/f'noisy_pair_{b}_{c}_{m}.npz')['ids']
        assert v.order_digest.eq(sha(a)).all() and len(a)==len(np.unique(a))==1400
        assert v.annotation_sha256.eq(pilot.metadata(b)['annotations'][c][1]).all()
        assert v.budget.tolist()==list(range(100,1400,100))
    path=HERE/'noisy_pair_lock.csv'
    blob=p.to_csv(index=False,float_format='%.10f').encode()
    if path.exists():assert path.read_bytes()==blob
    else:path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest())


def pair_score():
    d=pd.DataFrame([row for b in BANKS for row in trials(b,False,True)])
    assert len(d)==336 and d.changed.between(0,d.budget-100).all()
    assert d[d.budget.eq(100)].groupby(KEY).membership_key.nunique().eq(1).all()
    earlier=pd.read_csv(HERE/'noisy_share_trials.csv')
    check=d.merge(earlier,on=PAIR,validate='one_to_one')
    assert len(check)==112
    np.testing.assert_allclose(check.one_nn_x,check.one_nn_y,atol=1e-6)
    human_rows=d.merge(pd.read_csv(HERE/'class_pair_trials.csv'),on=PAIR,validate='one_to_one')
    assert len(human_rows)==84
    np.testing.assert_allclose(human_rows.one_nn_x,human_rows.one_nn_y,atol=1e-6)
    new=d[d.method.isin(class_pair.RULES)]
    full=pd.concat([earlier,new],ignore_index=True)
    assert full.groupby(KEY[:2]).annotation_sha256.nunique().eq(1).all()
    new.to_csv(HERE/'noisy_pair_trials.csv',index=False,float_format='%.7f')
    summary(full,'one_nn',True)


def pair_report():
    t=pd.read_csv(HERE/'noisy_pair_trials.csv')
    rows=pd.concat([pd.read_csv(HERE/b/f'human_cpu/{c}_noisy_share_{m}.csv').assign(method=m)
                    for m in class_pair.RULES for b in BANKS for c in cases(b)],ignore_index=True)
    d=t.merge(rows[PAIR+['cpu_mlp']],on=PAIR,validate='one_to_one')
    assert len(d)==len(rows)==48 and d.budget.isin(STEPS).all() and d.cpu_mlp.between(0,100).all()
    match=d.merge(pd.read_csv(HERE/'class_pair_mlp.csv'),on=PAIR,validate='one_to_one')
    assert len(match)==12
    np.testing.assert_allclose(match.cpu_mlp_x,match.cpu_mlp_y,rtol=0,atol=1e-6)
    d.to_csv(HERE/'noisy_pair_mlp.csv',index=False,float_format='%.7f')
    summary(pd.concat([pd.read_csv(HERE/'noisy_share_mlp.csv'),d],ignore_index=True),'cpu_mlp',True)


if __name__=='__main__':
    task=sys.argv[1]
    {'generate':generate,'lock':lock,'refs':refs,'score':score,'fit':fit,'report':report,
     'pair_lock':pair_lock,'pair_score':pair_score,'pair_report':pair_report}[task](*sys.argv[2:])
