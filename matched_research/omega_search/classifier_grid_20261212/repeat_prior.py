"""Check the exponent and the scatter estimator on two additional noise vectors."""
from ablate_prior import *
from bank import local, checked

CONF=LIB/'prototype_maxherding_20261211/confirmation'
DRAWS=(2026121201,2026121202)
CASES=['sym20','sym30','sym40','sym50']
BANKS=('byol','simclr','imagenet50')


def repeat(bank):
    ops=frozen()
    raw,_,_,eligible,obs,test,truth=validated(bank)
    nn=np.load(CACHE/f'{bank}_exact13.npy')
    audit=json.loads((LIB/'prototype_maxherding_20261211'/bank/'audit.json').read_text())
    assert hashlib.sha256(nn.astype('<i4').tobytes()).hexdigest()==audit['neighbor_hash']
    unit=ops['unit']
    ids=labeled(bank,'maxherding','clean',eligible,obs['clean'])[:1400]
    original=pd.read_csv(OUTPUT/f'{bank}.csv').assign(draw=0)
    original=original[['bank','draw','condition','budget','seed','annotation_sha256','membership_key','test_count',
                       'local','global','local_full','global_full','uncentered','mutual_uncentered']]
    order=hashlib.sha256(eligible[ids].astype('<i8').tobytes()).hexdigest()
    checks=[]
    frames=[original]
    for d in DRAWS:
        root=CONF/str(d)/bank
        f=pd.read_csv(root/'readouts.csv')
        desc=json.loads((root/'manifest.json').read_text())
        assert desc['orders']['maxherding']==order==audit['global_order_sha256']
        assert len(f)==56 and f.draw.eq(d).all() and set(f.condition)==set(CASES)
        for c in CASES:
            pin=desc['annotations'][c]
            y=checked(local(desc['noise_paths'][c]),pin)
            obs[(d,c)]=y[eligible]
        frames.append(f[[c for c in original if c in f]])
    data=pd.concat(frames,ignore_index=True)
    assert data.seed.eq(0).all() and data.bank.eq(bank).all() and data.test_count.eq(len(truth)).all()
    for r in data.itertuples():
        i=ids[:r.budget]
        key=(r.draw,r.condition) if r.draw else r.condition
        labels=obs[key][i]
        assert r.membership_key==membership(eligible[i],labels)
        if r.draw:
            m=json.loads((CONF/str(r.draw)/bank/'manifest.json').read_text())
            assert m['annotations'][r.condition]==r.annotation_sha256
        checks.append((i,labels))
    z,x=unit(raw),unit(test)
    mu=z.mean(0,dtype=np.float64)
    for variant,r,center,_ in scatter_variants(z,nn,ops):
        full_name={'uncentered':'uncentered_full','mutual_uncentered':'mutual_full'}.get(variant,variant)
        for name,exponent in ((full_name,.5),(variant.removesuffix('_full'),.25)):
            a,b=transform(z,x,mu,r,center,exponent,unit)
            scores=np.array([100*np.mean(ops['predict'](a,b,i,y)==truth) for i,y in checks])
            if name in original:
                np.testing.assert_allclose(original[name],scores[:len(original)],rtol=0,atol=1e-5)
            if name in ('global','local'):
                np.testing.assert_allclose(data[name],scores,rtol=0,atol=1e-5)
            data[name]=scores
            del a,b
            print(bank,name,'matched',len(scores),flush=True)
    save(data,OUTPUT/f'repeat_{bank}.csv')


def summarize(head='local_full'):
    references={'local_full':('local','global','global_full','uncentered_full','mutual_full'),
                'local':('global','uncentered','mutual_uncentered')}
    rows=[]
    for bank in BANKS:
        df=pd.read_csv(OUTPUT/f'repeat_{bank}.csv')
        for (draw,regime),d in df.groupby(['draw',df.condition.str.replace(r'^(a?sym)\d+$',r'\1',regex=True)]):
            for ref in references[head]:
                diff=(d[head]-d[ref]).round(6)
                rows.append(dict(bank=bank,draw=draw,regime=regime,ref=ref,wins=diff.gt(0).sum(),ties=diff.eq(0).sum(),cells=len(d),mean_pp=diff.mean()))
    out=pd.DataFrame(rows)
    save(out,OUTPUT/('replications.csv' if head=='local_full' else 'original_replications.csv'))
    print(out.query("regime=='sym' and draw>0").groupby(['bank','ref']).agg({'wins':'sum','cells':'sum','mean_pp':'mean'}).round(4))


if __name__=='__main__':
    for bank in BANKS:
        repeat(bank)
    summarize()
    summarize('local')
