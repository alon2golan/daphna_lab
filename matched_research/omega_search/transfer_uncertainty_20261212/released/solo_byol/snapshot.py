"""Capture the exact calibrated native logits used at 100 clean labels for independent replay."""
import json,sys,tempfile
from pathlib import Path
import numpy as np
import torch
from run import ROOT,CACHE,DATA,fitter,native,mass,sha,file_sha,save_json
from geometry import count

def main():
    hist=np.load(CACHE/'cold.npy');ids=np.load(DATA/'eligible_rows.npy');known=np.load(DATA/'train_targets.npy')[ids[hist]];x=np.load(DATA/'eligible.npy');z=native.norm(x);cfg=fitter.config();torch.set_num_threads(1)
    rng=np.random.RandomState(0);rng.permutation(len(x));can=rng.permutation(np.setdiff1d(np.arange(len(x)),hist))[:count()(100,100,35000)];relevant=np.r_[hist,can];key=native.study.membership_key(ids[hist],known)
    probe=mass.native_posterior(native.evaluate,cpu=True);path=CACHE/'frozen_clean_100'
    p,margin,meta=probe(x,z,hist,known,cfg,path);head=native.evaluate.a.model.MLPClassifierTorch(x.shape[1],256,100);head.load_state_dict(torch.load(path/'best.pt',weights_only=True,map_location='cpu')['state_dict']);head.eval();tau=float(meta['temperature']);logits=np.empty((len(x),100),np.float32)
    with torch.inference_mode():
        for group in [relevant,np.setdiff1d(np.arange(len(x)),relevant)]:
            for lo in range(0,len(group),128):
                j=group[lo:lo+128];logits[j]=head(torch.from_numpy(z[j])).numpy()
    probs=torch.softmax(torch.from_numpy(logits)/tau,dim=1).numpy();expected=np.load(CACHE/'probabilities'/(key+'.npz'))['p'];np.testing.assert_array_equal(expected,probs)
    np.save(CACHE/'clean100_raw_logits.npy',logits);np.save(CACHE/'clean100_rows.npy',hist)
    save_json(ROOT/'frozen_clean100.json',dict(raw_logits_file_sha256=file_sha(CACHE/'clean100_raw_logits.npy'),temperature=tau,actual_posterior_sha256=sha(probs),candidate_sha256=sha(can),cold_sha256=sha(hist),clean_membership=key,full_rows=45000,retrained_exact_posterior=True))
    print('Fresh native retraining reproduced all 4.5 million actual clean posterior entries.',flush=True)
if __name__=='__main__':main()
