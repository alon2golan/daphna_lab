"""Votes for a target from the full region of its closest labeled image."""
import numpy as np
REGION=('region','region_joint','region_rival','region_fallback')
NAMES=tuple('pc_closer_every_'+m for m in REGION)

def score(name,current,pred,owner,near,covered):
    count=np.zeros((len(owner),int(owner.max())+1),np.int64)
    np.add.at(count,(current,pred),1)
    size=count.sum(1)
    same=count[np.arange(len(owner)),owner]
    certain=count.max(1)-same
    disagreement=(size-same)[current]/size[current]
    if name=='region': vote=disagreement
    elif name=='region_rival':vote=certain[current]/size[current]
    elif name in ('region_fallback','region_joint'):
        local=np.mean(pred[near]!=owner[current,None],axis=1)
        vote=(np.where(certain[current]>0,local,~covered)
              if name=='region_fallback' else local*disagreement)
    else:raise ValueError(name)
    return np.rint(vote*100000).astype(np.int64)


def top_two(name,logits,pred,nearest,near,covered):
    if logits.shape[1]>1:
        logits[np.arange(len(pred)),pred]=-np.inf
        second=logits.argmax(axis=1)
    else:
        second=pred
    one=pred[near]!=nearest[:,None]
    both=one&(second[near]!=nearest[:,None])
    number=both.sum(1)
    if name=='two':return number
    if name=='two_cover':return np.where(covered,number,near.shape[1])
    if name=='two_half':return number+one.sum(1)
    raise ValueError(name)
