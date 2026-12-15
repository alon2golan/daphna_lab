"""Vary the allowed pool and refit the complete geometry for each acquisition prefix."""
from engine import *

def score(t,z,q,mean,d,hot):
    # A zero residual for every class gives the identity after unit normalization.
    S=covariance(d.double())
    w=power(eig(S),.25)
    p=unit((z-mean)@w)
    x=unit((q-mean)@w)
    return t.predict(x,hot.transpose(-2,-1)@p,hot.sum(-2).unsqueeze(-1))

def run(t,i):
    ids=t.orders[i]
    # One independent random ranking per acquisition, shared by all pool fractions.
    perm=torch.as_tensor(np.random.default_rng(2001+i).permutation(len(t.z)),device=DEV)
    names=['within','pool0','pool1','pool5','pool10','pool25','pool50','pool75']
    totals={k:0 for k in names}
    counts={k:[] for k in names}
    for b in range(100,2001,100):
        chosen=ids[:b]
        z=t.z[chosen]
        hot=t.onehot[i,:,:b]
        mask=torch.ones(len(t.z),dtype=torch.bool,device=DEV)
        mask[chosen]=False
        remaining=perm[mask[perm]]
        for name in names:
            start=sync()
            if name=='within':
                # Within-observed-class scatter uses no hidden class information.
                pieces=[]
                for c in range(t.C):
                    h=hot[c]
                    means=(h.T@z)/h.sum(0).clamp_min(1)[:,None]
                    d=z-means[t.labels[i,c,:b]]
                    pieces.append(score(t,z,t.t,t.mu,d,h[None]))
                res=torch.cat(pieces,0)
            else:
                p=int(name[4:])
                take=round(len(remaining)*p/100)
                ix=torch.cat([chosen,remaining[:take]])
                x=t.z[ix]
                d=residual(x,neighbors(x,13))
                res=score(t,z,t.t,x.mean(0),d,hot)
                if not p:
                    # Isolate only the covariance: keep the full-pool mean.
                    counts.setdefault('labeled_D',[]).append(score(t,z,t.t,t.mu,d,hot))
            counts[name].append(res)
            totals[name]+=sync()-start
        print(i,b,round(sync()-t.start,1),flush=True)
    for name,rows in counts.items():
        t.scores[name]=torch.stack(rows,1).cpu().numpy().astype('int16')
        t.times[name]=round(totals.get(name,0),5)
    t.save()

if __name__=='__main__':
    bank,i=sys.argv[1:3]
    run(Trial(bank,'pool'+i),int(i))
