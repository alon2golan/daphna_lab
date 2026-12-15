"""Vary only the weight given to the global cosine scores as label coverage increases."""
from common import *
import sys,time
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

SCHEDULES=[5,15,30,60,120]
GLOBAL=[.25,.4]
BUDGETS=list(range(100,2001,100))+ENDPOINTS
def unit(z):return z/np.linalg.norm(z,axis=-1,keepdims=True).clip(min=1e-20)
def fit(d):
    d=d.astype('float64')
    d-=d.mean(0)
    e,v=eigh(d.T@d/len(d))
    return np.maximum(e,e.mean()*1e-6),v
def transform(E,l,a,x):
    e,v=E
    M=((v*((1-l)*e+l*e.mean())**(-a))@v.T).astype('float32')
    return unit(x@M)
def run(i,draw,extra=False):
    b=BANKS[i%3]
    s=i//3
    start=time.monotonic()
    m,el=checked(b)
    nv=Path(m['source'])/'inputs'/('validation.npy' if b=='imagenet50' else 'partitions/validation_indices.npy')
    val=np.load(nv)
    truth=np.r_[arr(*m['annotations']['clean'])[val],arr(Path(m['view'])/'test_targets.npy',m['test_targets_sha256'])]
    x=arr(m['train'],m['raw_hash'])
    z=unit(x[el])
    test=arr(Path(m['view'])/'test_features.npy',m['test_features_sha256'])
    q=unit(np.concatenate([x[val],test]))
    raw=arr(OLD/f'{b}.npz',m['input_hash'])
    near=raw['near']
    ids=(np.random.default_rng(s+10*draw).permutation(len(el))[:10000] if s<10
         else get(b,'maxherding' if s==10 else 'probcover'))
    if not draw or s>=10:np.testing.assert_array_equal(ids[:2000],raw['orders'][s])
    draw_info=read(OLD/'repeats.json')[b][str(draw)] if draw else {}
    y=np.stack([arr(*draw_info.get(c,m['annotations'][c]))[el][ids] for c in m['cases']])
    H=50 if b=='imagenet50' else 100
    X=np.r_[z[ids],q]-z.mean(0,dtype=np.float64).astype('float32')
    eg=fit(z)
    if extra:
        methods={f'greg{l:g}_a{a:g}': transform(eg,l,a,X)
                 for l,a in [(.5,.5),(.3,.5),(.75,.75)]}
    else:
        residual=z.copy()
        for j in range(0,len(z),256):
            residual[j:j+256]-=z[near[j:j+256]].mean(1)
        local=transform(fit(residual),.75,1.25,X)
        methods={'reg0.75_a1.25':local}
        for a in GLOBAL:methods[f'k0_a{a:g}']=transform(eg,0,a,X)
    sums={k:np.zeros((len(y),H,z.shape[1]),'float32') for k in methods}
    counts=np.zeros((len(y),H),int)
    output={}
    left=0
    for j,n in enumerate(BUDGETS):
        scores={}
        for c,labels in enumerate(y):np.add.at(counts[c],labels[left:n],1)
        for key0,mat in methods.items():
            for c,labels in enumerate(y):np.add.at(sums[key0][c],labels[left:n],mat[left:n])
            scores[key0]=(unit(sums[key0]).reshape(-1,z.shape[1])@mat[10000:].T).reshape(len(y),H,-1)
        def measure(k,a):
            a[counts==0]=-np.inf
            pred=a.argmax(axis=1)==truth
            scores2=output.setdefault(k,np.zeros((len(y),36,2),np.int16))
            scores2[:,j,0]=pred[:,:len(val)].sum(1)
            scores2[:,j,1]=pred[:,len(val):].sum(1)
        if not extra:
            low=scores['reg0.75_a1.25']
            for a in GLOBAL:
                high=scores[f'k0_a{a:g}']
                for t in [0]+SCHEDULES:
                    r=n/(n+t*H) if t else .5
                    measure(f'fusion{a:g}_b{t}',low*(1-r)+high*r)
        for k,p in scores.items():measure(k,p)
        left=n
    save(ROOT/('scores_global' if extra else 'scores_mix')/b/f'd{draw}_{s}.npz',**output)
    print(b,s,draw,round(time.monotonic()-start,1))
if __name__=='__main__':
    with threadpool_limits(3):run(int(sys.argv[1]),int(sys.argv[2]),"extra" in sys.argv[3:])
