"""Verify every MLP training set, including the additional native ImageNet50 PC order."""
import pandas as pd
import numpy as np
from available_cpu import ADD, order, HERE, inputs, BANKS, cases, STEPS, pilot, KEY, PAIR
from direction_interval import original, ref_frame
from noise_report import controls
from transfer_cpu import orders
from available_score import exactly

CONTROLS=['fine_pc','previous_pc','uherding','maxherding','published','native_pc']
ARMS=['disagreement','available','mix_disagreement','mix_available']


def selection(b,c,m,e,y):
    if m in ADD or m=='native_pc':return order(b,m,c,e,y)
    if m in ('maxherding','uherding'):return orders(b,c,m)
    if m=='previous_pc':
        if b=='byol':return original(b,c,'probcover',e)
        assert b=='imagenet50'
        return np.load(HERE/f'scale_{b}.npz')['plain_850']
    assert m in ('fine_pc','disagreement')
    return np.load(HERE/f'available_{b}.npz')[c+'_'+m]


def audit_published(b,x,test,truth,e,y,ann):
    # The CPU control was trained on the paired-margin rerun. Compare it with the
    # separately archived paper control before rendering either one.
    if b=='byol':
        archived=pd.read_csv(HERE.parent/'adaptive_coverage/published_uherding/accuracy.csv')
    else:
        archived=pd.read_csv(HERE.parent/'graph_variance_weight_20261211/released_controls/accuracy.csv')
        archived=archived[archived.bank.eq(b)]
    ref=archived.set_index(['condition','budget'])
    rows=[]
    for c in cases(b):
        ids=order(b,'published',c,e,y[c])
        sim=test@x[ids].T
        for n in range(100,1401,100):
            row=ref.loc[(c,n)]
            assert row.annotation_sha256==ann[c][1]
            a=ids[:n]
            key=pilot.membership(e[a],y[c][a])
            score=100*np.mean(y[c][a[sim[:,:n].argmax(axis=1)]]==truth)
            same=key==row.membership_key
            assert same==(not (b=='imagenet50' and c=='sym50' and n>=800)),(b,c,n,same)
            if same:assert abs(score-row.one_nn)<1.e-6
            rows.append(dict(bank=b,condition=c,budget=n,seed=0,annotation_sha256=ann[c][1],
                        membership_key=key,archived_membership=row.membership_key,
                        one_nn=score,archived_one_nn=row.one_nn,identical=same))
    return pd.DataFrame(rows)


def check(b):
    x,test,truth,e,y,_,_,_,_,ann=inputs(b)
    assert b=='imagenet50' or 'cifar100n' in y
    published=audit_published(b,x,test,truth,e,y,ann)
    previous=pd.read_csv(HERE/'revisit_mlp.csv')
    previous=previous[previous.bank.eq(b)&previous.method.isin([*CONTROLS,'disagreement'])]
    controls_b=controls().query('bank==@b').set_index(['condition','budget'])
    extra=ADD+(['native_pc'] if b=='imagenet50' else [])
    methods=extra+previous.method.unique().tolist()
    raw=ref_frame(b).query("method=='probcover'").set_index(['condition','budget'])
    out=[]
    for c in cases(b):
        for m in methods:
            ids=selection(b,c,m,e,y[c])
            sim=test@x[ids[:1400]].T
            for n in STEPS:
                a=ids[:n]
                key=pilot.membership(e[a],y[c][a])
                nn=100*np.mean(y[c][a[sim[:,:n].argmax(axis=1)]]==truth)
                if m=='published':
                    r=published[(published.condition==c)&(published.budget==n)].iloc[0]
                    assert r.membership_key==key and abs(nn-r.one_nn)<1.e-6
                    assert abs(r.archived_one_nn-controls_b.loc[(c,n),m])<1.e-6
                if m in ('fine_pc','maxherding','uherding'):
                    assert abs(nn-controls_b.loc[(c,n),m])<1.e-6,(b,c,n,m,nn,controls_b.loc[(c,n),m])
                if m=='native_pc' or (b=='byol' and m=='previous_pc') or (b=='simclr' and m=='fine_pc'):
                    assert raw.loc[(c,n),'membership_key']==key
                    assert abs(nn-raw.loc[(c,n),'one_nn'])<1.e-6
                out.append(dict(bank=b,condition=c,method=m,budget=n,seed=0,
                    annotation_sha256=ann[c][1],membership_key=key,one_nn=nn))
    t=pd.DataFrame(out)
    replay=t.merge(previous,on=PAIR,validate='one_to_one')
    assert len(replay)==len(previous)
    np.testing.assert_allclose(replay.one_nn_x,replay.one_nn_y,atol=1.e-6)
    return t,previous,extra,published


def main():
    rows=[]
    replays=[]
    for b in BANKS:
        t,previous,extra,details=check(b)
        replays.append(details)
        records=[]
        for m in extra:
            for c in cases(b):
                new=pd.read_csv(HERE/b/f'human_cpu/{c}_avail_{m}.csv')
                assert new.bank.eq(b).all() and new.condition.eq(c).all() and sorted(new.budget)==STEPS
                records.append(new.assign(method=m))
        fits=pd.concat([*records,previous.drop(columns='one_nn')])
        joined=t.merge(fits,on=PAIR,validate='one_to_one')
        assert len(joined)==len(t)==len(fits)
        rows.append(joined)
    exactly('published_replay.csv',pd.concat(replays).to_csv(index=False,float_format='%.7f').encode())
    all_fits=pd.concat(rows)
    assert len(all_fits)==24*8+15+6 and all_fits.cpu_mlp.between(0,100).all()
    assert all_fits.groupby(KEY).annotation_sha256.nunique().eq(1).all()
    paired=pd.concat([pd.read_csv(HERE/f'available_{s}trials.csv') for s in ('','mix_')])
    matched=all_fits.merge(paired,on=PAIR,validate='one_to_one')
    assert len(matched)==120
    np.testing.assert_allclose(matched.one_nn_x,matched.one_nn_y,atol=1.e-6)
    all_fits.to_csv(HERE/'available_mlp.csv',index=False,float_format='%.7f')
    rows=[]
    for metric in ['one_nn','cpu_mlp']:
        t=all_fits.pivot(index=KEY,columns='method',values=metric).reset_index()
        t['originals']=t[CONTROLS].max(axis=1)
        for (b,c),g in t.groupby(KEY[:2]):
            assert sorted(g.budget)==STEPS
            for m in ARMS:
                for r in ['originals','disagreement','fine_pc','maxherding','published','uherding','available','mix_disagreement']:
                    if m==r:continue
                    diff=(g[m]-g[r]).round(6)
                    rows.append(dict(bank=b,condition=c,method=m,reference=r,metric=metric,limit=1400,
                        wins=diff.gt(0).sum(),ties=diff.eq(0).sum(),n=3,mean_pp=diff.mean()))
    result=pd.DataFrame(rows)
    result.to_csv(HERE/'available_mlp_summary.csv',index=False,float_format='%.7f')
    d=result[result.reference.eq('originals')]
    print(d.groupby([d.condition.str.rstrip('0123456789'),'metric','method']).agg(
        w=('wins','sum'),n=('n','sum'),pp=('mean_pp','mean')).round(3).to_string())


if __name__=='__main__':main()
