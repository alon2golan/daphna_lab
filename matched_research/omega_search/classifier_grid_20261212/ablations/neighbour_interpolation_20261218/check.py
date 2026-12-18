"""Small algebra and identity checks without scoring the benchmark test set."""
from study import *
from lock import read_scores


def check():
    torch.manual_seed(17)
    rng=np.random.default_rng(42)
    for size in (1,3,19):
        z=rng.normal(size=(size,8)).astype(np.float32)
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        p=z.sum(0);p/=np.linalg.norm(p)
        actual=adjusted(z,p)
        assert np.isfinite(actual).all()
        d=z-z.mean(0)
        for v,rho in zip(actual,RHO):
            expected=np.linalg.solve(np.eye(8)+rho*8*(d.T@d)/len(z),p)
            np.testing.assert_allclose(expected,v,atol=1e-6)
    x=unit(torch.randn(2000,9))
    q=unit(torch.randn(30,9))
    y=torch.randint(0,5,(3,2000))
    y[:,:100]=0
    u,present=means(x,y,5)
    a=scores(q,u)
    t=torch.randint(0,5,(len(q),))
    recorded=count(a,present,t)
    assert a.shape==(30,3,20,5) and recorded.shape==(3,20)
    assert (recorded[:,0]==int((t==0).sum())).all()
    for i in (0,5,19):
        b=BUDGETS[i]
        for c in range(3):
            ids=y[c,:b]
            seen=ids.unique()
            m=unit(torch.stack([x[:b][ids==v].sum(0) for v in seen]))
            assert recorded[c,i]==int((seen[(q@m.T).argmax(1)]==t).sum())
    b=blend(torch.zeros_like(a),torch.ones_like(a),45,100)
    np.testing.assert_allclose(b[0,0,:,0].numpy(),np.array(BUDGETS)/(np.array(BUDGETS)+4500))
    assert len({*ALL})==174
    assert read(HOME/'protocol.json')['pin']==PIN
    for bank in BANKS:
        n,nq,shape,sha=load(bank,'validation',metadata_only=True)
        assert shape==(12,5 if bank=='imagenet50' else 6,2000)
        print(bank,n,nq,shape,sha[:12])
    print('All preflight checks passed.')


if __name__=='__main__':check()
