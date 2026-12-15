"""Rebuild selected blend predictions directly from images and compare saved correct counts."""
from verify_input import *
from assemble import S
def unit(z):return z / np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-20)
def apply(v,alpha,add):
    v-=v.mean(0)
    e,Q=np.linalg.eigh(v.T@v/len(v))
    return (Q*(e.clip(min=e.mean()*1.e-6)+add*e.mean())**(-alpha))@Q.T
def replay():
    bundle=dict(np.load(UI/'neighbour_extended.npz'))
    rows=[]
    for b in BANKS:
        x,_,_,el,y,test,truth=validated(b)
        m=read(ROOT.parent/f'{b}.json')
        z=unit(x.astype(float))
        query=unit(test.astype(float))
        ids=np.load(ROOT.parent/f'{b}.npz')['near']
        d=z.copy()
        for j in range(0,len(z),512):
            d[j:j+512]-=z[ids[j:j+512]].mean(1)
        low=apply(d,1.25,3)
        high=apply(z.copy(),.4,0)
        centered=np.concatenate([z,query])-z.mean(0)
        maps=[unit(centered@mat) for mat in (low,high)]
        C=50 if b=='imagenet50' else 100
        cases=m['cases']
        for draw in (0,1,2):
            for sel,n,c in [(0,2500,'clean'),(1,6500,'sym30'),(10,1400,'sym40'),(10,10000,'sym50'),(11,9500,'sym20'),(11,10000,cases[-1])]:
                ix=(np.random.default_rng(10*draw+sel).permutation(len(z)) if sel<10 else get(b,['maxherding','probcover'][sel-10]))[:n]
                obs=y[c][ix]
                if draw and c.startswith('sym'):
                    path,pin=read(ROOT.parent/'repeats.json')[b][str(draw)][c]
                    obs=arr(local(Path(path)),pin)[el][ix]
                cls=np.unique(obs)
                L,G=[mat[len(z):]@unit(np.array([mat[ix][obs==a].mean(0) for a in cls])).T for mat in maps]
                weight=n/(n+30*C)
                saved=np.load(ROOT/'scores_mix'/b/f'd{draw}_{sel}.npz')
                for name,v in [(S,L),('k0_a0.4',G),('fusion0.4_b30',L*(1-weight)+G*weight)]:
                    count=int((cls[v.argmax(1)]==truth).sum())
                    predicted=int(saved[name][cases.index(c),ALL.index(n),1])
                    rows.append(dict(bank=b,draw=draw,selection=sel,budget=n,condition=c,variant=name,replayed=count,saved=predicted))
                    assert abs(count-predicted)<=2,(rows[-1])
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'replay_long.csv',index=False)
    print('Replayed',len(df),'exact',int((df.saved==df.replayed).sum()),'largest difference',abs(df.saved-df.replayed).max())
if __name__=='__main__':replay()
