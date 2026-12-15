"""Score the frozen study at additional budgets and run the ten-parent follow-ups."""
from common import *
import sys,time,csv
sys.path.append(str(OLD))
from engine import Trial,torch,unit,eig,covariance,residual,neighbors,power,DEV,sync,F
from alternatives import intrinsic,blend,radii,shrink,base
from variants import design
ORIG=list(range(100,2001,100))
class Expanded(Trial):
    def __init__(self,bank,job,draw=0,full=False):
        super().__init__(bank,job)
        m,el=checked(bank)
        self.budgets=(ORIG if full else [])+ENDPOINTS
        self.B=len(self.budgets)
        old=self.orders.cpu().numpy()
        seq=[np.random.default_rng(i+draw*10).permutation(len(el))[:10000] for i in range(10)]
        seq+=[get(bank,'maxherding'),get(bank,'probcover')]
        ix=np.stack(seq).astype(np.int64)
        assert ix.shape==(12,10000) and all(np.unique(x).size==10000 for x in ix)
        np.testing.assert_array_equal(ix[10 if draw else 0:,:2000],old[10 if draw else 0:])
        m2=read(OLD/'repeats.json')[bank][str(draw)] if draw else {}
        ys=[]
        for c in m['cases']:
            ys.append(arr(*m2.get(c,m['annotations'][c]))[el][ix])
        self.orders=torch.as_tensor(ix,device=DEV)
        self.labels=torch.as_tensor(np.stack(ys,axis=1),device=DEV,dtype=torch.long)
        self.onehot=F.one_hot(self.labels,self.H).float()
        self.log.update(budgets=self.budgets,draw=draw,order_sha=hashlib.sha256(ix.tobytes()).hexdigest())
        assert self.onehot.shape[:3]==(12,len(ys),10000)
    def record(self,name,correct,start):
        assert correct.shape==(self.S,self.C,self.B,2)
        self.scores[name]=correct.cpu().numpy().astype('int16')
        self.times[name]=round(sync()-start,5)
    def proto(self,name,z,t,rule='cosine',start=None):
        if start is None:start=sync()
        pieces=[]
        # Sum each consecutive 100-label block once and sample its cumulative sum.
        pick=torch.tensor([b//100-1 for b in self.budgets],device=DEV)
        for i in range(self.S):
            x=z[self.orders[i]].reshape(1,100,100,-1)
            hot=self.onehot[i].reshape(self.C,100,100,self.H)
            m=(hot.transpose(-1,-2)@x).cumsum(1).index_select(1,pick)
            n=hot.sum(-2).cumsum(1).index_select(1,pick).unsqueeze(-1)
            pieces.append(self.predict(t,m,n,rule))
        self.record(name,torch.cat(pieces).view(self.S,self.C,self.B,2),start)
    def save(self):
        self.log.update(seconds=sync()-self.start,device=torch.cuda.get_device_name(),validation=self.nv,test=len(self.truth)-self.nv,times=self.times)
        path=ROOT/'results'/self.bank/(self.job+'.npz')
        save(path,**self.scores,info=json.dumps(self.log))
        print('Saved',path,len(self.scores),self.log['seconds'],flush=True)

def run(b,i,kind):
    if kind=='pool':
        import budget_pool
        budget_pool.run(Expanded(b,'pool'+str(i)),i)
        return
    if kind=='sweep':
        k=[13,0,1,2,3,5,7,10,20,30,50,100,200,500,1000][i]
        t=Expanded(b,'sweep'+str(k))
        t.sweep(k)
    elif kind=='alt':
        import budget_alt
        t=Expanded(b,'alt'+str(i))
        if i<4:[intrinsic,blend,shrink,radii][i](t)
        elif i<7:budget_alt.knn(t,['raw','local','global'][i-4])
        else:budget_alt.two(t)
    elif kind=='rep':
        t=Expanded(b,'repeat'+str(i),i)
        import budget_repeat
        budget_repeat.grid(t,i)
    elif kind=='child':
        k=[13,50,100,5,30,200][i]
        t=Expanded(b,'child'+str(k),0,True)
        E=base(t) if k==13 else eig(covariance(residual(t.z,neighbors(t.z,k)).double()))
        e,v=E
        for key,meta in design().items():
            if meta['k']!=k:continue
            l=meta['l']
            t.proto(key,*t.mapped(((1-l)*e+l*e.mean(),v),meta['a'],normalize=meta['unit']))
    else:raise ValueError(kind)
    t.save()

if __name__=='__main__':
    id=int(sys.argv[1])
    run(BANKS[id%3],id//3,sys.argv[2])
