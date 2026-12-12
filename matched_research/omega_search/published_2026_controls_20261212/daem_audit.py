from pathlib import Path
import numpy as np
import torch
from daem_binding import execute,load


def verify(source):
    rng=np.random.RandomState(81);raw=rng.normal(size=(24,8)).astype(np.float32);z=raw/np.linalg.norm(raw,axis=1,keepdims=True)
    torch.manual_seed(81);head=torch.nn.Linear(8,4);hist=np.array([7,2,14,20]);remaining=np.setdiff1d(np.arange(len(raw)),hist)
    sel=load(source,raw,'toy')
    selected,rest,_,sigma=execute(sel,'toy',z,hist,remaining,head,'cpu',rng,torch.Generator().manual_seed(5).get_state(),count=5)
    logits=head(torch.from_numpy(z[remaining])).detach().numpy();probs=np.exp(logits-logits.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
    top=np.sort(probs,axis=1);ambiguity=1-top[:,-1]+top[:,-2];sort=np.argsort(ambiguity)[::-1];unc=ambiguity[sort];cand=remaining[sort]
    distance=np.linalg.norm(z[cand,None]-z[None,cand],axis=2);valid=np.sort(distance[distance>1e-6]);lower_median=valid[(len(valid)-1)//2]
    np.testing.assert_allclose(sigma,.35*lower_median,rtol=1e-5)
    kernel=np.exp(-distance**2/(2*sigma**2+1e-8))*(distance<=3*np.sort(distance,axis=1)[:,1,None]);field=kernel@unc
    expected=[]
    for t in range(5):
        rep=kernel[:,expected]@unc[expected] if expected else np.zeros(len(cand));score=(2*(t+1)/len(cand))*unc*field-2*unc*rep-unc**2
        score[expected]=-np.inf;expected.append(int(score.argmax()))
    np.testing.assert_array_equal(selected,cand[expected]);np.testing.assert_array_equal(rest,np.setdiff1d(remaining,selected))
    print('Published DAEM selected all five independent closed-form reference rows.',flush=True)
