"""Independent tests of budget endpoints, selection, aggregation and coverage."""
from regimes import *
def check():
    p=dict(np.load(UI/'neighbour_extended.npz',allow_pickle=False))
    df=pd.read_csv(ROOT/'budget_winners.csv')
    active=pd.read_csv(ROOT/'active_only.csv')
    assert len(df)==42 and len(active)==21
    assert set(df.settings)=={len(p['keys'])}
    assert np.all(df.maximum+1e-6>=df.accuracy)
    for c in ('clean','sym','human'):
        val,test=[score(p,0,c,i) for i in (0,1)]
        for table,scope in [(df[(df.scheme=='paper') & df.case.eq(c)],slice(None)),
                             (active[active.case.eq(c)],slice(1,None))]:
            assert table.tier.tolist()==TIERS
            assert table.band.tolist()==['100–2,000','2,500–6,000','6,500–10,000']
            baseline=np.maximum(test[L],test[G])[:,scope]
            assert table.pairs.sum()==baseline.size
            for r,start,end in zip(table.itertuples(),[0,20,28],[20,28,36]):
                winner=max(val,key=lambda k:val[k][:,scope,...,start:end].mean())
                assert r.choice==winner
                x=test[winner][:,scope,...,start:end]
                delta=x-baseline[...,start:end]
                assert r.wins==(delta>1e-8).sum() and r.ties==(abs(delta)<1e-8).sum()
                np.testing.assert_allclose([r.accuracy,r.gain],[x.mean(),delta.mean()],rtol=0,atol=6e-7)
        early=df[(df.scheme=='early')&df.case.eq(c)]
        assert early.band.tolist()==['100–1,400','1,500–3,000','3,500–10,000']
        assert early.pairs.sum()==test[L].size
    if len(list((ROOT/'results').glob('*/pool*.npz')))==36:
        archive=dict(np.load(UI/'neighbour_ablations.npz'))
        assert len(p['keys'])==460 and set(archive['keys'])<=set(p['keys'])
        for b in BANKS:
            for oldid,k in enumerate(archive['keys']):
                arr=p[b+'0'][list(p['keys']).index(k)]
                np.testing.assert_array_equal(arr[:,:,:20],archive[b+'0'][oldid])
    print('Validated band winners, matched gains, denominators and original checkpoints.')
if __name__=='__main__':check()
