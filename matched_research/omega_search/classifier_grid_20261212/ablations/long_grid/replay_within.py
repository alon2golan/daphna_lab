"""Independent double-precision reconstruction of the middle-budget active-learning winner."""
from replay_long import *
def verify():
    bundle=dict(np.load(UI/'neighbour_extended.npz'))
    rows=[]
    for b in BANKS:
        x,_,_,el,labels,test,truth=validated(b)
        z=unit(x.astype('float64'))
        q=unit(test.astype('float64'))
        mu=z.mean(0)
        cases=read(ROOT.parent/f'{b}.json')['cases']
        for name in ['clean']+(['cifar100n'] if b!='imagenet50' else []):
            for si,method in enumerate(['maxherding','probcover'],10):
                for n in ENDPOINTS[:8]:
                    ix=get(b,method)[:n]
                    obs=labels[name][ix]
                    cls,group=np.unique(obs,return_inverse=True)
                    y=z[ix]
                    means=np.stack([y[obs==c].mean(0) for c in cls])
                    transform=apply(y-means[group],.25,0)
                    h=unit((y-mu)@transform)
                    prototypes=unit(np.stack([h[obs==c].sum(0) for c in cls]))
                    # Cosine ranking omits the class-independent query normalization.
                    guess=cls[((q-mu)@(transform@prototypes.T)).argmax(1)]
                    count=int((guess==truth).sum())
                    saved=int(bundle[b+'0'][list(bundle['keys']).index('within'),si,cases.index(name),ALL.index(n),1])
                    rows.append(dict(bank=b,selection=method,budget=n,condition=name,replayed=count,saved=saved))
                    assert abs(count-saved)<=2,rows[-1]
                print(b,name,method,'checked',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'replay_within.csv',index=False)
    print(len(df),'checked',(df.saved==df.replayed).sum(),'exact')
if __name__=='__main__':verify()
